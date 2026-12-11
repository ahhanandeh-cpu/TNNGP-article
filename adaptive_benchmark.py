"""Controlled fixed-parameter adaptive response-Vecchia study, single-threaded."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'; os.environ['MKL_NUM_THREADS']='1'
import numpy as np, scipy, time, json, resource
from scipy.spatial import cKDTree
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.special import ndtr
from numba import njit
from pathlib import Path
BASE=Path(__file__).parent
@njit(cache=True)
def taper(d,g):
    if np.isinf(g): return 1.
    u=d/g
    return (1-u)**4*(1+4*u) if u<1 else 0.
@njit(cache=True)
def root(p,i):
    while p[i]!=i: p[i]=p[p[i]]; i=p[i]
    return i
@njit(cache=True)
def plan(d,D,m,g,block):
    if not block or np.isinf(g): return np.arange(m),np.array([0,m]),m**3,m*m
    p=np.arange(m); active=np.zeros(m,np.bool_)
    for i in range(m):
        for j in range(i):
            if D[i,j]<g: p[root(p,i)]=root(p,j)
    for i in range(m):
        p[i]=root(p,i)
        if d[i]<g: active[p[i]]=True
    ids=np.empty(m,np.int64); cuts=np.empty(m+1,np.int64); cuts[0]=0; a=0; b=0; cost=0; mem=0
    for i in range(m):
        if p[i]==i and active[i]:
            start=a
            for j in range(m):
                if p[j]==i: ids[a]=j; a+=1
            b+=1; cuts[b]=a; cost+=(a-start)**3; mem+=(a-start)**2
    return ids[:a],cuts[:b+1],cost,mem
@njit(cache=True)
def coeff(d,D,ix,cuts,g,phi,r,m):
    b=np.zeros(m); f=1+r
    for l in range(len(cuts)-1):
        lo,hi=cuts[l],cuts[l+1]; q=hi-lo
        if q==0: continue
        L=np.empty((q,q)); w=np.empty(q); v=np.empty(q)
        for a in range(q):
            ia=ix[lo+a]
            for c in range(a+1):
                ic=ix[lo+c]; h=D[ia,ic]; z=np.exp(-h/phi)*taper(h,g)+(r if a==c else 0.)
                for t in range(c): z-=L[a,t]*L[c,t]
                L[a,c]=np.sqrt(z) if a==c else z/L[c,c]
            z=np.exp(-d[ia]/phi)*taper(d[ia],g)
            for t in range(a): z-=L[a,t]*w[t]
            w[a]=z/L[a,a]; f-=w[a]*w[a]
        for a in range(q-1,-1,-1):
            z=w[a]
            for t in range(a+1,q): z-=L[t,a]*v[t]
            v[a]=z/L[a,a]; b[ix[lo+a]]=v[a]
    return b,f
@njit(cache=True)
def geom(x,z,idx,m):
    d=np.empty(m); D=np.empty((m,m))
    for a in range(m):
        ia=idx[a]; d[a]=np.sqrt((x[ia,0]-z[0])**2+(x[ia,1]-z[1])**2)
        for b in range(a+1):
            ib=idx[b]; D[a,b]=D[b,a]=np.sqrt((x[ia,0]-x[ib,0])**2+(x[ia,1]-x[ib,1])**2)
    return d,D
@njit(cache=True)
def kl(A,b0,f0,b,f):
    delta=b-b0; z=0.
    for a in range(len(b)):
        for c in range(len(b)): z+=delta[a]*A[a,c]*delta[c]
    return max(0.,.5*(np.log(f/f0)+(f0+z)/f-1.))
@njit(cache=True)
def calibrate(x,z,idx,counts,phi,r,eps,allowtaper):
    n,k=idx.shape; indices=np.full((n,k),-1,np.int32); ends=np.zeros((n,k),np.int16); nn=np.zeros(n,np.int16); nb=np.zeros(n,np.int16); gamma=np.full(n,np.inf); rad=np.full(n,np.inf); risk=np.zeros(n); costs=np.zeros(n,np.int64); mem=np.zeros(n,np.int64)
    for i in range(n):
        m=counts[i]
        if m==0: continue
        d,D=geom(x,z[i],idx[i],m); A=np.exp(-D/phi)+r*np.eye(m)
        p,c,cost,storage=plan(d,D,m,np.inf,False); b0,f0=coeff(d,D,p,c,np.inf,phi,r,m)
        bp,bc,bg,br,loss=p,c,np.inf,np.inf,0.; best=cost+storage
        sizes=np.array([0,1,3,5,10,15,20,30,40,50,75,100,m])
        for s in sizes:
            if s>m: continue
            pp,cc,co,me=plan(d,D,s,np.inf,False)
            if co+me>=best: continue
            b,f=coeff(d,D,pp,cc,np.inf,phi,r,m); loss1=kl(A,b0,f0,b,f)
            if loss1<=eps:
                bp,bc,bg,br,loss=pp,cc,np.inf,(d[s-1] if s>0 else 0.),loss1; best=co+me; cost,storage=co,me
        if allowtaper:
            gs=np.array([.5*phi,phi,2*phi,4*phi,.5*d[-1],d[-1],2*d[-1]])
            for s in sizes:
                if s==0 or s>m: continue
                for g in gs:
                    if g<=0: continue
                    pp,cc,co,me=plan(d,D,s,g,True)
                    if co+me>=best: continue
                    b,f=coeff(d,D,pp,cc,g,phi,r,m); loss1=kl(A,b0,f0,b,f)
                    if loss1<=eps:
                        bp,bc,bg,br,loss=pp,cc,g,d[s-1],loss1; best=co+me; cost,storage=co,me
        nn[i]=len(bp); nb[i]=len(bc)-1 if len(bp)>0 else 0
        for a in range(len(bp)): indices[i,a]=idx[i,bp[a]]
        for a in range(nb[i]): ends[i,a]=bc[a+1]
        gamma[i]=bg; rad[i]=br; risk[i]=loss; costs[i]=cost; mem[i]=storage
    return indices,ends,nn,nb,gamma,rad,risk,costs,mem
@njit(cache=True)
def fixed(x,z,idx,counts,rad,g,block):
    n,k=idx.shape; indices=np.full((n,k),-1,np.int32); ends=np.zeros((n,k),np.int16); nn=np.zeros(n,np.int16); nb=np.zeros(n,np.int16); gamma=np.full(n,g); costs=np.zeros(n,np.int64); mem=np.zeros(n,np.int64)
    for i in range(n):
        m=counts[i]; d,D=geom(x,z[i],idx[i],m); s=0
        while s<m and d[s]<=rad: s+=1
        pp,cc,co,me=plan(d,D,s,g,block); nn[i]=len(pp); nb[i]=len(cc)-1 if len(pp)>0 else 0
        for a in range(len(pp)): indices[i,a]=idx[i,pp[a]]
        for a in range(nb[i]): ends[i,a]=cc[a+1]
        costs[i]=co; mem[i]=me
    return indices,ends,nn,nb,gamma,np.full(n,rad),np.zeros(n),costs,mem
@njit(cache=True)
def evaluate(x,z,y,indices,ends,nn,nb,gamma,phi,r):
    n=len(z); mu=np.zeros(n); f=np.full(n,1+r); sum_b=np.zeros(n)
    for i in range(n):
        for l in range(nb[i]):
            lo=0 if l==0 else ends[i,l-1]; hi=ends[i,l]; q=hi-lo
            d,D=geom(x,z[i],indices[i,lo:hi],q); b,v=coeff(d,D,np.arange(q),np.array([0,q]),gamma[i],phi,r,q)
            f[i]-=1+r-v
            for a in range(q): mu[i]+=b[a]*y[indices[i,lo+a]]; sum_b[i]+=b[a]
    return mu,f,sum_b

def neighbors(x,z,k,train):
    n=len(x); k=min(k,n); out=np.zeros((len(z),k),np.int32); counts=np.zeros(len(z),np.int16); tree=cKDTree(x)
    if not train:
        _,a=tree.query(z,k=k); out[:]=a.reshape(len(z),k); counts[:]=k; return out,counts
    pending=np.arange(1,n); q=min(n,max(2*k,32))
    while len(pending):
        new=[]; chunk=max(1,min(1024,2000000//q))
        for start in range(0,len(pending),chunk):
            rows=pending[start:start+chunk]; _,a=tree.query(x[rows],k=q); a=a.reshape(len(rows),q)
            for row,j in enumerate(rows):
                b=a[row][a[row]<j][:k]
                if len(b)<min(k,j) and q<n: new.append(j)
                else: out[j,:len(b)]=b; counts[j]=len(b)
        pending=np.array(new,dtype=int); q=min(n,q*2)
    return out,counts

def gen(n,seed,design):
    rng=np.random.default_rng(seed); size=256 if n<50000 else 512; grid=np.arange(size)*100/size; xy=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1); xx=xy.reshape(-1,2); M=4*size; d=np.minimum(np.arange(M),M-np.arange(M))*100/size; dist=np.hypot(d[:,None],d[None,:]); params=[(1.,12.)] if design=='regular' else [(1.,6.),(2.,20.)]; fields=[]
    for sig,phi in params:
        eig=np.fft.fft2(sig*np.exp(-dist/phi)).real
        if eig.min()<-1e-8: raise ValueError(eig.min())
        fields.append(np.fft.ifft2(np.sqrt(np.maximum(eig,0))*np.fft.fft2(rng.normal(size=(M,M)))).real[:size,:size])
    f=fields[0].copy()
    if len(fields)>1: f[size//2:]=fields[1][size//2:]
    if design=='regular':
        side=int(np.ceil(np.sqrt(n))); a=np.round(np.linspace(0,size-1,side)).astype(int); ix=(a[:,None]*size+a[None,:]).ravel(); ix=rng.choice(ix,n,replace=False)
    elif design=='irregular': ix=rng.choice(size*size,n,replace=False)
    else:
        centers=np.array([[12,15],[12,42],[12,80],[37,18],[37,48],[37,78],[62,15],[62,42],[62,80],[87,18],[87,48],[87,78]])
        w=np.full(len(xx),.002)
        for c in centers: w+=np.exp(-np.sum((xx-c)**2,axis=1)/(2*2.8**2))
        ix=rng.choice(size*size,n,replace=False,p=w/w.sum())
    ix=ix[rng.permutation(n)]; return xx[ix],f.ravel()[ix]+rng.normal(0,np.sqrt(.1),n),params

def scores(y,mu,v):
    s=np.sqrt(v); a=(y-mu)/s; crps=s*(a*(2*ndtr(a)-1)+2*np.exp(-a*a/2)/np.sqrt(2*np.pi)-1/np.sqrt(np.pi)); return dict(rmspe=float(np.sqrt(np.mean((y-mu)**2))),coverage=float(np.mean(abs(a)<=1.95996398454)),width=float(np.mean(2*1.95996398454*s)),crps=float(np.mean(crps)))
def exact(x,y,z,phi,sig):
    start=time.perf_counter(); A=np.exp(-scipy.spatial.distance.cdist(x,x)/phi); A.flat[::len(x)+1]+=.1/sig; L=cho_factor(A,lower=True,check_finite=False); c=np.exp(-scipy.spatial.distance.cdist(x,z)/phi); mu=c.T@cho_solve(L,y,check_finite=False); w=solve_triangular(L[0],c,lower=True,check_finite=False); v=sig*(1+.1/sig-np.sum(w*w,axis=0)); return mu,v,time.perf_counter()-start
ALL=['Global NNGP','Regional NNGP','Regional radial','Fixed taper dense','Fixed taper blocks','Adaptive radius','AT-NNGP']
def run(n,seed,design,k,eps=.005,methods=None):
    x,y,params=gen(n,seed,design); N=int(.8*n); X,Y,Z,YZ=x[:N],y[:N],x[N:],y[N:]; out=[]; groups=[(np.ones(N,bool),np.ones(n-N,bool),params[0])] if len(params)==1 else [(X[:,0]<50,Z[:,0]<50,params[0]),(X[:,0]>=50,Z[:,0]>=50,params[1])]; methods=methods or ALL; cache={}
    for mode in methods+(['Exact regional GP'] if n<=5000 and methods==ALL else []):
        pred=np.empty(len(Z)); var=np.empty(len(Z)); cal=search=etime=0.; C=M=refC=0; risks=[]; tap=active=multi=tot=0; loglik=0.; rads=[]; gammas=[]
        gs=[(np.ones(N,bool),np.ones(n-N,bool),(1.,12.) if len(params)==1 else (1.5,12.))] if mode=='Global NNGP' else groups
        for j,(tr,te,(sig,phi)) in enumerate(gs):
            xx,yy,zz=X[tr],Y[tr],Z[te]; r=.1/sig
            if mode=='Exact regional GP': pred[te],var[te],t=exact(xx,yy,zz,phi,sig); etime+=t; continue
            key=('G' if mode=='Global NNGP' and len(params)>1 else 'R',j)
            if key not in cache:
                t=time.perf_counter(); a,na=neighbors(xx,xx,k,True); b,nb=neighbors(xx,zz,k,False); cache[key]=(np.vstack([a,b]),np.r_[na,nb],time.perf_counter()-t)
            ix,counts,st=cache[key]; search+=st; z=np.vstack([xx,zz]); t=time.perf_counter()
            if mode.startswith('Adaptive') or mode=='AT-NNGP': p=calibrate(xx,z,ix,counts,phi,r,eps,mode=='AT-NNGP')
            else:
                rad=3*phi if mode in ['Regional radial','Fixed taper dense','Fixed taper blocks'] else np.inf; g=3*phi if mode.startswith('Fixed') else np.inf; p=fixed(xx,z,ix,counts,rad,g,mode=='Fixed taper blocks')
            cal+=time.perf_counter()-t; times=[]
            for repeat in range(3):
                t=time.perf_counter(); mu,f,sb=evaluate(xx,z,yy,*p[:5],phi,r); times.append(time.perf_counter()-t)
            etime+=float(np.median(times)); assert np.all(f>0); pred[te]=mu[len(xx):]; var[te]=sig*f[len(xx):]; loglik+=float(-.5*np.sum(np.log(2*np.pi*sig*f[:len(xx)])+(yy-mu[:len(xx)])**2/(sig*f[:len(xx)])))
            C+=int(p[7].sum()); M+=int(p[8].sum()); refC+=int(np.sum(counts.astype(np.int64)**3)); tap+=int(np.isfinite(p[4]).sum()); active+=int(p[2].sum()); multi+=int((p[3]>1).sum()); tot+=len(z); risks.extend(p[6].tolist()); rads.extend(p[5][np.isfinite(p[5])].tolist()); gammas.extend(p[4][np.isfinite(p[4])].tolist())
        row=dict(n=n,ntrain=N,seed=seed,design=design,k=k,eps=eps,model=mode,**scores(YZ,pred,var),calibration=cal,search=search,evaluation=etime,cubic=C,squares=M,ref_cubic=refC,mean_neighbors=active/max(1,tot),taper_fraction=tap/max(1,tot),multi_fraction=multi/max(1,tot),max_kl=max(risks,default=0),mean_kl=float(np.mean(risks)) if risks else 0.,loglik=loglik,median_radius=float(np.median(rads)) if rads else None,median_gamma=float(np.median(gammas)) if gammas else None,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024); out.append(row)
        print(n,design,k,mode,'RMSPE',round(row['rmspe'],4),'eval',round(etime,3),'cal',round(cal,2),'taper',round(row['taper_fraction'],3),'multi',round(row['multi_fraction'],3),'kbar',round(row['mean_neighbors'],1),flush=True)
    return out

def warmup():
    x=np.array([[0.,0.],[1.,0.],[3.,0.]]); ix,ct=neighbors(x,x,2,True); p=calibrate(x,x,ix,ct,1.,.1,.005,True); q=fixed(x,x,ix,ct,2.,2.,True); evaluate(x,x,np.ones(3),*p[:5],1.,.1)
if __name__=='__main__':
    warmup(); out=[]; fname=BASE/'adaptive_results.json'
    jobs=[(5000,20261205+i,d,50,.005,None) for d in ['regular','irregular','clustered'] for i in range(3)]
    jobs += [(5000,20261205,'clustered',k,.005,ALL[1:]) for k in [20,30,100]]
    jobs += [(n,20261205,'clustered',50,.005,ALL) for n in [20000,50000,100000]]
    jobs += [(5000,20261205,'clustered',50,e,['Adaptive radius','AT-NNGP']) for e in [.001,.02,.05]]
    for job in jobs: out+=run(*job); fname.write_text(json.dumps(out,indent=2))
