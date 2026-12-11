"""Target-preserving residual block tapering. Extends adaptive_benchmark.py."""
from adaptive_benchmark import *
@njit(cache=True)
def residual_coeff(d,D,ids,cuts,phi,r,m):
    a=1+r; u=np.zeros(m); t=0.
    for l in range(len(cuts)-1):
        lo,hi=cuts[l],cuts[l+1]; q=hi-lo
        if q==0: continue
        L=np.empty((q,q)); w=np.empty(q); v=np.empty(q); c=np.empty(q)
        for i in range(q): c[i]=np.exp(-d[ids[lo+i]]/phi)
        for i in range(q):
            for j in range(i+1):
                z=np.exp(-D[ids[lo+i],ids[lo+j]]/phi)+(r if i==j else 0.)-c[i]*c[j]/a
                for h in range(j): z-=L[i,h]*L[j,h]
                L[i,j]=np.sqrt(z) if i==j else z/L[j,j]
            z=c[i]
            for j in range(i): z-=L[i,j]*w[j]
            w[i]=z/L[i,i]; t+=w[i]*w[i]
        for i in range(q-1,-1,-1):
            z=w[i]
            for j in range(i+1,q): z-=L[j,i]*v[j]
            v[i]=z/L[i,i]; u[ids[lo+i]]=v[i]
    return u/(1+t/a),a*a/(a+t)
@njit(cache=True)
def augment(x,z,idx,counts,phi,r,eps,p):
    indices,ends,nn,nb,gamma,rad,risk,costs,mem=p
    for i in range(len(z)):
        m=counts[i]
        if m<2: continue
        d,D=geom(x,z[i],idx[i],m); A=np.exp(-D/phi)+r*np.eye(m); b0,f0=coeff(d,D,np.arange(m),np.array([0,m]),np.inf,phi,r,m)
        best=costs[i]+mem[i]; sizes=np.array([3,5,10,15,20,30,40,50,75,100,m]); gs=np.array([.05*phi,.1*phi,.25*phi,.5*phi,phi,.25*d[-1],.5*d[-1]])
        for s in sizes:
            if s>m: continue
            for g in gs:
                if g<=0: continue
                # Graph with every component active, as residual taper preserves c.
                pp,cc,co,me=plan(np.zeros(m),D,s,g,True)
                if len(cc)<=2 or co+me>=best: continue
                b,f=residual_coeff(d,D,pp,cc,phi,r,m); loss=kl(A,b0,f0,b,f)
                if loss<=eps:
                    best=co+me; costs[i]=co; mem[i]=me; nn[i]=len(pp); nb[i]=len(cc)-1; gamma[i]=-g; rad[i]=d[s-1]; risk[i]=loss
                    for a in range(len(pp)): indices[i,a]=idx[i,pp[a]]
                    for a in range(nb[i]): ends[i,a]=cc[a+1]
    return p
@njit(cache=True)
def eval_residual(x,z,y,p,phi,r):
    indices,ends,nn,nb,gamma,rad,risk,costs,mem=p
    n=len(z); mu=np.zeros(n); f=np.full(n,1+r); sb=np.zeros(n); a=1+r
    for i in range(n):
        g=gamma[i]; total=0.
        for l in range(nb[i]):
            lo=0 if l==0 else ends[i,l-1]; hi=ends[i,l]; q=hi-lo; d,D=geom(x,z[i],indices[i,lo:hi],q)
            if g<0:
                b,v=residual_coeff(d,D,np.arange(q),np.array([0,q]),phi,r,q)
                t=a*a/v-a; total+=t; b=b*(1+t/a)
            else:
                b,v=coeff(d,D,np.arange(q),np.array([0,q]),g,phi,r,q); f[i]-=a-v
            for j in range(q): mu[i]+=b[j]*y[indices[i,lo+j]]; sb[i]+=b[j]
        if g<0: mu[i]/=1+total/a; sb[i]/=1+total/a; f[i]=a*a/(a+total)
    return mu,f,sb

def run_res(n,seed,design,k,eps=.005):
    x,y,params=gen(n,seed,design); N=int(.8*n); X,Y,Z,YZ=x[:N],y[:N],x[N:],y[N:]; groups=[(np.ones(N,bool),np.ones(n-N,bool),params[0])] if len(params)==1 else [(X[:,0]<50,Z[:,0]<50,params[0]),(X[:,0]>=50,Z[:,0]>=50,params[1])]
    pred=np.empty(len(Z)); var=np.empty(len(Z)); cal=search=etime=0.; C=M=refC=0; risks=[]; tap=res=active=multi=tot=0
    for j,(tr,te,(sig,phi)) in enumerate(groups):
        xx,yy,zz=X[tr],Y[tr],Z[te]; r=.1/sig; t=time.perf_counter(); ai,na=neighbors(xx,xx,k,True); bi,nb=neighbors(xx,zz,k,False); ix,counts=np.vstack([ai,bi]),np.r_[na,nb]; search+=time.perf_counter()-t; z=np.vstack([xx,zz]); t=time.perf_counter(); p=calibrate(xx,z,ix,counts,phi,r,eps,True); p=augment(xx,z,ix,counts,phi,r,eps,p); cal+=time.perf_counter()-t
        times=[]
        for rep in range(3):
            t=time.perf_counter(); mu,f,sb=eval_residual(xx,z,yy,p,phi,r); times.append(time.perf_counter()-t)
        etime+=float(np.median(times)); pred[te]=mu[len(xx):]; var[te]=sig*f[len(xx):]; C+=int(p[7].sum()); M+=int(p[8].sum()); refC+=int(np.sum(counts.astype(np.int64)**3)); tap+=int(np.isfinite(p[4]).sum()); res+=int((p[4]<0).sum()); active+=int(p[2].sum()); multi+=int((p[3]>1).sum()); tot+=len(z); risks.extend(p[6].tolist())
    row=dict(n=n,ntrain=N,seed=seed,design=design,k=k,eps=eps,model='AT-NNGP residual',**scores(YZ,pred,var),calibration=cal,search=search,evaluation=etime,cubic=C,squares=M,ref_cubic=refC,mean_neighbors=active/tot,taper_fraction=tap/tot,residual_fraction=res/tot,multi_fraction=multi/tot,max_kl=max(risks),mean_kl=float(np.mean(risks)),peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print('RES',n,design,k,row,flush=True); return row

def stress(k,eps=.005,seed=418,rep=250):
    # independent neighborhoods with two compact clusters on opposite sides of target.
    rng=np.random.default_rng(seed+k); phi=1.; r=.1; result=[]; rows=[]
    for i in range(rep):
        h=rng.uniform(.45,.8); x=np.r_[rng.normal([-h,0],[.025,.025],size=(k//2,2)),rng.normal([h,0],[.025,.025],size=(k-k//2,2))]; x=x[np.argsort(np.linalg.norm(x,axis=1))]; z=np.zeros((1,2)); ix=np.arange(k,dtype=np.int32)[None,:]; ct=np.array([k],np.int16); d,D=geom(x,z[0],ix[0],k); A=np.exp(-D)+r*np.eye(k); c=np.exp(-d); b0,f0=coeff(d,D,np.arange(k),np.array([0,k]),np.inf,phi,r,k); C=np.block([[np.array([[1+r]]),c[None,:]],[c[:,None],A]]); v=np.linalg.cholesky(C)@rng.normal(size=k+1); y=v[1:]; truth=v[0]
        p0=fixed(x,z,ix,ct,np.inf,np.inf,False); pa=calibrate(x,z,ix,ct,phi,r,eps,False); ps=calibrate(x,z,ix,ct,phi,r,eps,True); pr=augment(x,z,ix,ct,phi,r,eps,tuple(vv.copy() for vv in ps))
        # forced exact residual-block factorization for known two-lobe structure; evaluated risk independently.
        pp,cc,co,me=plan(np.zeros(k),D,k,.25,True); br,fr=residual_coeff(d,D,pp,cc,phi,r,k); B=np.exp(-D)+r*np.eye(k)-np.outer(c,c)/(1+r); mask=np.zeros((k,k));
        for l in range(len(cc)-1): ids=pp[cc[l]:cc[l+1]]; mask[np.ix_(ids,ids)]=1
        Ar=B*mask+np.outer(c,c)/(1+r); bd=np.linalg.solve(Ar,c); fd=1+r-c@bd; assert np.max(abs(bd-br))<1e-9 and abs(fd-fr)<1e-9
        for name,p in [('Reference',p0),('Adaptive radius',pa),('Adaptive Wendland',ps),('Adaptive residual',pr)]:
            mu,f,_=eval_residual(x,z,y,p,phi,r); times=[]
            for _ in range(3):
                t=time.perf_counter()
                for h1 in range(30): eval_residual(x,z,y,p,phi,r)
                times.append((time.perf_counter()-t)/30)
            rows.append(dict(k=k,rep=i,model=name,y=float(truth),mu=float(mu[0]),var=float(f[0]),kl=float(p[6][0]),cubic=int(p[7][0]),squares=int(p[8][0]),neighbors=int(p[2][0]),blocks=int(p[3][0]),residual=bool(p[4][0]<0),eval_s=float(np.median(times))))
        rows.append(dict(k=k,rep=i,model='Forced two-block residual',y=float(truth),mu=float(br@y),var=float(fr),kl=float(kl(A,b0,f0,br,fr)),cubic=int(co),squares=int(me),neighbors=k,blocks=len(cc)-1,residual=True,eval_s=None))
    for model in sorted({v['model'] for v in rows}):
        rr=[v for v in rows if v['model']==model]; sc=scores(np.array([v['y'] for v in rr]),np.array([v['mu'] for v in rr]),np.array([v['var'] for v in rr])); result.append(dict(k=k,model=model,**sc,**{key:float(np.mean([v[key] for v in rr])) for key in ['kl','cubic','squares','neighbors','blocks','residual']},max_kl=max(v['kl'] for v in rr),eval_s=float(np.mean([v['eval_s'] for v in rr])) if rr[0]['eval_s'] is not None else None))
    return rows,result

if __name__=='__main__':
    warmup(); x=np.array([[0.,0.],[1.,0.],[3.,0.]]); ix,ct=neighbors(x,x,2,True); p=calibrate(x,x,ix,ct,1.,.1,.005,True); p=augment(x,x,ix,ct,1.,.1,.005,p); eval_residual(x,x,np.ones(3),p,1.,.1)
    raw=[]; stats=[]
    for k in [20,30,50,100]:
        a,b=stress(k); raw+=a; stats+=b; (BASE/'stress_results.json').write_text(json.dumps(stats,indent=2)); (BASE/'stress_raw.json').write_text(json.dumps(raw)); print('STRESS',k,b,flush=True)
    rows=[]
    jobs=[(5000,20261205+i,d,50,.005) for d in ['regular','irregular','clustered'] for i in range(3)]
    jobs += [(n,20261205,'clustered',50,.005) for n in [20000,50000,100000]]
    jobs += [(5000,20261205,'clustered',k,.005) for k in [20,30,100]]
    jobs += [(5000,20261205,'clustered',50,e) for e in [.001,.02,.05]]
    for n,seed,d,k,e in jobs:
        rows.append(run_res(n,seed,d,k,e)); (BASE/'residual_results.json').write_text(json.dumps(rows,indent=2))
