"""Finite-grid Bayesian response experiment with all-grid KL screening.
Independent fixed discrete prior on phi and nugget ratio, continuous conjugate beta/sigma^2.
Training-only partition; frozen graph. No MCMC convergence claim.
"""
from residual_benchmark import *
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from scipy.stats import invgamma
@njit(cache=True)
def screen(x,z,ix,counts,p,grid,eps):
    inds,ends,nn,nb,gamma,rad,risk,costs,mem=p; rejected=0; maxrisk=0.
    for i in range(len(z)):
        m=counts[i]
        if m==0: continue
        if nn[i]==m and np.isinf(gamma[i]): continue
        d,D=geom(x,z[i],ix[i],m); pp=np.empty(nn[i],np.int64); cuts=np.zeros(nb[i]+1,np.int64)
        for a in range(nn[i]):
            for b in range(m):
                if inds[i,a]==ix[i,b]: pp[a]=b; break
        for a in range(nb[i]): cuts[a+1]=ends[i,a]
        mx=0.; okay=True
        for v in grid:
            phi,r=v; A=np.exp(-D/phi)+r*np.eye(m); b0,f0=coeff(d,D,np.arange(m),np.array([0,m]),np.inf,phi,r,m)
            if gamma[i]<0: b,f=residual_coeff(d,D,pp,cuts,phi,r,m)
            else: b,f=coeff(d,D,pp,cuts,gamma[i],phi,r,m)
            loss=kl(A,b0,f0,b,f); mx=max(mx,loss)
            if loss>eps: okay=False; break
        if not okay:
            for a in range(m): inds[i,a]=ix[i,a]
            ends[i,0]=m; nn[i]=m; nb[i]=1; gamma[i]=np.inf; rad[i]=np.inf; risk[i]=0.; costs[i]=m**3; mem[i]=m*m; rejected+=1
        else: risk[i]=mx; maxrisk=max(maxrisk,mx)
    return p,rejected,maxrisk

def partition(X,Y,XT):
    e=Y-Y.mean(); pairs=cKDTree(X).query_pairs(2.,output_type='ndarray'); delta=(e[pairs[:,0]]-e[pairs[:,1]])**2; scores=[]
    for a in range(2):
        c=np.median(X[:,a]); m=X[:,a]<=c; V=abs(np.log((e[m].var()+1e-8)/(e[~m].var()+1e-8))); near=(abs(X[pairs[:,0],a]-c)<=2)&(abs(X[pairs[:,1],a]-c)<=2); across=m[pairs[:,0]]!=m[pairs[:,1]]; cross=delta[near&across]; within=delta[near&~across]; J=np.log((cross.mean()+1e-8)/(within.mean()+1e-8)) if len(cross)>=20 and len(within)>=20 else 0.; scores.append((max(V/.7,J/np.log(2)),a,c))
    score,a,c=max(scores); return ([(X[:,a]<=c,XT[:,a]<=c),(X[:,a]>c,XT[:,a]>c)],(int(a),float(c))) if score>1 else ([(np.ones(len(X),bool),np.ones(len(XT),bool))],None)

def run_grid(n,k=30,seed=20261208):
    x,y,params=gen(n,seed,'irregular'); N=int(.8*n); X,Y,Z,YZ=x[:N],y[:N],x[N:],y[N:]; groups,split=partition(X,Y,Z); grid=np.array([(p,r) for p in [6.,12.,24.] for r in [.05,.1,.2]]); rng=np.random.default_rng(seed+1); out=[]
    for mode in ['Regional NNGP','Adaptive radius','AT-NNGP residual']:
        pred=np.empty((800,len(Z))); reg=[]; start=time.perf_counter(); C=0; reference=0
        for j,(tr,te) in enumerate(groups):
            xx,yy,zz=X[tr],Y[tr],Z[te]; z=np.vstack([xx,zz]); t=time.perf_counter(); a,na=neighbors(xx,xx,k,True); b,nb=neighbors(xx,zz,k,False); ix,counts=np.vstack([a,b]),np.r_[na,nb]; st=time.perf_counter()-t; t=time.perf_counter(); rejected=0; maxrisk=0.
            if mode=='Regional NNGP': p=fixed(xx,z,ix,counts,np.inf,np.inf,False)
            else:
                p=calibrate(xx,z,ix,counts,12.,.1,.005,mode=='AT-NNGP residual')
                if mode=='AT-NNGP residual': p=augment(xx,z,ix,counts,12.,.1,.005,p)
                p,rejected,maxrisk=screen(xx,z,ix,counts,p,grid,.005)
            ct=time.perf_counter()-t; t=time.perf_counter(); logp=[]; pars=[]; nreg=len(xx); a0=2+nreg/2
            for phi,r in grid:
                mu,f,sb=eval_residual(xx,z,yy,p,phi,r); w=(yy-mu[:nreg]); h=1-sb[:nreg]; W=1/f[:nreg]; A=.01+np.dot(h*h,W); m=np.dot(h*w,W)/A; b0=1+.5*(np.dot(w*w,W)-m*m*A); logp.append(-.5*np.log(f[:nreg]).sum()-.5*np.log(A)-a0*np.log(b0)); pars.append((m,A,b0,mu[nreg:],f[nreg:],1-sb[nreg:]))
            evalt=time.perf_counter()-t; weights=np.exp(np.array(logp)-logsumexp(logp)); states=rng.choice(len(grid),800,p=weights); draws=np.empty((800,3)); pp=np.empty((800,len(zz)))
            for i,state in enumerate(states):
                phi,r=grid[state]; m,A,b0,mu,f,h=pars[state]; sig=b0/rng.gamma(a0); beta=m+rng.normal()*np.sqrt(sig/A); pp[i]=mu+h*beta+rng.normal(size=len(zz))*np.sqrt(sig*f); draws[i]=phi,sig,sig*r
            pred[:,te]=pp; C+=int(p[7].sum()); reference+=int(np.sum(counts.astype(np.int64)**3)); reg.append(dict(n=nreg,weights=weights.tolist(),mean=draws.mean(axis=0).tolist(),lo=np.quantile(draws,.025,axis=0).tolist(),hi=np.quantile(draws,.975,axis=0).tolist(),screen_reject=int(rejected),max_kl=float(maxrisk),search=st,calibration=ct,eval_grid=evalt,mean_neighbors=float(p[2].mean()),residual_fraction=float(np.mean(p[4]<0))))
        mean=pred.mean(axis=0); lo,hi=np.quantile(pred,[.025,.975],axis=0); S=len(pred); crps=float(np.mean(np.mean(abs(pred-YZ),axis=0)-np.sum((2*np.arange(1,S+1)-S-1)[:,None]*np.sort(pred,axis=0),axis=0)/S**2)); row=dict(n=n,ntrain=N,k=k,model=mode,split=split,rmspe=float(np.sqrt(np.mean((mean-YZ)**2))),coverage=float(np.mean((YZ>=lo)&(YZ<=hi))),width=float(np.mean(hi-lo)),crps=crps,time=time.perf_counter()-start,cubic=C,ref_cubic=reference,regions=reg); out.append(row); print('GRID',row,flush=True)
    return out
if __name__=='__main__':
    warmup(); x=np.array([[0.,0.],[1.,0.],[3.,0.]]); ix,ct=neighbors(x,x,2,True); p=calibrate(x,x,ix,ct,1.,.1,.005,True); p=augment(x,x,ix,ct,1.,.1,.005,p); eval_residual(x,x,np.ones(3),p,1.,.1); screen(x,x,ix,ct,p,np.array([[1.,.1]]),.005)
    rows=[]
    for n in [12500,50000]: rows+=run_grid(n); (BASE/'grid_results.json').write_text(json.dumps(rows,indent=2))
