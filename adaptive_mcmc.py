"""Continuous covariance-parameter Metropolis sampling using the adaptive residual plan.
Plan calibrated once at training-only pilot; no continuum-wide KL assertion.
"""
from grid_bayes import *
from scipy.optimize import minimize
from scipy.stats import rankdata
from scipy.special import ndtri

def diagnostics(draws):
    # Rank-normalized split R-hat and approximate split-chain initial-positive-sequence ESS.
    a=np.array(draws); m,n,p=a.shape; half=n//2; s=np.concatenate([a[:,:half],a[:,-half:]],axis=0); M,N,_=s.shape
    def transform(x):
        rr=rankdata(x.ravel(),method='average'); return ndtri((rr-.375)/(len(rr)+.25)).reshape(x.shape)
    def rhat(x):
        W=x.var(axis=1,ddof=1).mean(); B=N*x.mean(axis=1).var(ddof=1); return np.sqrt(((N-1)*W/N+B/N)/W) if W>0 else np.nan
    def ess(x):
        W=x.var(axis=1,ddof=1).mean(); B=N*x.mean(axis=1).var(ddof=1); vp=(N-1)*W/N+B/N
        if vp<=0: return np.nan
        q=x-x.mean(axis=1,keepdims=True); ac=np.array([np.sum(q[:,:N-l]*q[:,l:],axis=1).mean()/N for l in range(N)])
        rho=1-(W-ac)/vp; rho[0]=1.; total=0.; prev=np.inf
        for l in range(0,N-1,2):
            pair=rho[l]+rho[l+1]
            if pair<0: break
            pair=min(pair,prev); total+=pair; prev=pair
        return min(M*N,M*N/max(1.,-1+2*total))
    R=[]; E=[]; T=[]
    for j in range(p):
        x=s[:,:,j]; z=transform(x); fold=transform(abs(x-np.median(x))); R.append(float(max(rhat(z),rhat(fold)))); E.append(float(ess(z))); lo,hi=np.quantile(x,[.05,.95]); T.append(float(min(ess((x<=lo).astype(float)),ess((x>=hi).astype(float)))))
    return R,E,T

def run(n=12500,k=30,steps=1500,seed=20261208):
    x,y,_=gen(n,seed,'irregular'); N=int(.8*n); X,Y,Z,YZ=x[:N],y[:N],x[N:],y[N:]; groups,split=partition(X,Y,Z); rng=np.random.default_rng(seed+19); pred=np.empty((2*(steps//2//3),len(Z))); reg=[]; t0=time.perf_counter(); center=np.log([12.,.1]); count=0
    for j,(tr,te) in enumerate(groups):
        xx,yy,zz=X[tr],Y[tr],Z[te]; z=np.vstack([xx,zz]); nreg=len(xx); a0=2+nreg/2; t=time.perf_counter(); ai,na=neighbors(xx,xx,k,True); bi,nb=neighbors(xx,zz,k,False); ix,counts=np.vstack([ai,bi]),np.r_[na,nb]; st=time.perf_counter()-t
        # Fit a low-cost fixed k<=10 pilot, then freeze the adaptive plan at the pilot mode.
        t=time.perf_counter(); pi=fixed(xx,z,ix[:,:min(k,10)],np.minimum(counts,10),np.inf,np.inf,False)
        def evaluate(v,p):
            if np.any(abs(v-center)>8): return -np.inf,None
            phi,r=np.exp(v); mu,f,sb=eval_residual(xx,z,yy,p,phi,r); w=yy-mu[:nreg]; h=1-sb[:nreg]; W=1/f[:nreg]; A=.01+np.dot(h*h,W); m=np.dot(h*w,W)/A; b0=1+.5*(np.dot(w*w,W)-m*m*A); lp=-.5*np.log(f[:nreg]).sum()-.5*np.log(A)-a0*np.log(b0)-.5*np.sum(((v-center)/1.5)**2); return lp,(m,A,b0,mu[nreg:],f[nreg:],1-sb[nreg:])
        pilot=minimize(lambda v:-evaluate(v,pi)[0],center,method='Nelder-Mead',options={'maxiter':100}).x; ph,r=np.exp(pilot); p=calibrate(xx,z,ix,counts,ph,r,.005,True); p=augment(xx,z,ix,counts,ph,r,.005,p); cal=time.perf_counter()-t
        t=time.perf_counter(); v0=minimize(lambda v:-evaluate(v,p)[0],pilot,method='Nelder-Mead',options={'maxiter':100}).x; delta=.015; I=np.eye(2)*delta; vbase=evaluate(v0,p)[0]; H=np.zeros((2,2));
        for a in range(2): H[a,a]=-(evaluate(v0+I[a],p)[0]+evaluate(v0-I[a],p)[0]-2*vbase)/delta**2
        H[0,1]=H[1,0]=-(evaluate(v0+I[0]+I[1],p)[0]-evaluate(v0+I[0]-I[1],p)[0]-evaluate(v0-I[0]+I[1],p)[0]+evaluate(v0-I[0]-I[1],p)[0])/(4*delta**2)
        eig,V=np.linalg.eigh(H); proposal=(V*(1/np.maximum(eig,.1)))@V.T*(2.38**2/2); chains=[]; pars=[]; acc=[]; pr=[]
        for ch in range(2):
            v=v0+rng.normal(0,.09,2); lp,ev=evaluate(v,p); accepted=0; d=[]; full=[]
            for it in range(steps):
                u=v+rng.multivariate_normal(np.zeros(2),proposal); lu,eu=evaluate(u,p)
                if np.log(rng.random())<lu-lp: v,lp,ev=u,lu,eu; accepted+=1
                if it>=steps//2:
                    m,A,b0,mu,f,h=ev; sig=b0/rng.gamma(a0); beta=m+rng.normal()*np.sqrt(sig/A); phi,r=np.exp(v); full.append([phi,sig,sig*r,beta]);
                    if (it-steps//2)%3==0: pr.append(mu+h*beta+rng.normal(size=len(zz))*np.sqrt(sig*f)); d.append([phi,sig,sig*r,beta])
            chains.append(full); pars.extend(d); acc.append(accepted/steps)
        P=np.asarray(pars); D=np.asarray(chains); rh,bulk,tail=diagnostics(D); pred[:,te]=np.array(pr); row=dict(n=nreg,pilot=np.exp(pilot).tolist(),calibration_parameters=np.exp(pilot).tolist(),mean=P.mean(axis=0).tolist(),lo=np.quantile(P,.025,axis=0).tolist(),hi=np.quantile(P,.975,axis=0).tolist(),rhat=rh,ess_bulk=bulk,ess_tail=tail,accept=acc,steps=steps,search=st,calibration=cal,sampling_seconds=time.perf_counter()-t,mean_neighbors=float(p[2].mean()),residual_fraction=float(np.mean(p[4]<0)),max_kl_nominal=float(p[6].max())); reg.append(row); np.savez_compressed(BASE/f'adaptive_mcmc_region{j}.npz',draws=D); print(row,flush=True)
    mean=pred.mean(axis=0); lo,hi=np.quantile(pred,[.025,.975],axis=0); S=len(pred); crps=float(np.mean(np.mean(abs(pred-YZ),axis=0)-np.sum((2*np.arange(1,S+1)-S-1)[:,None]*np.sort(pred,axis=0),axis=0)/S**2)); row=dict(n=n,ntrain=N,k=k,model='AT-NNGP continuous MH',split=split,rmspe=float(np.sqrt(np.mean((mean-YZ)**2))),coverage=float(np.mean((YZ>=lo)&(YZ<=hi))),width=float(np.mean(hi-lo)),crps=crps,time=time.perf_counter()-t0,regions=reg); (BASE/'adaptive_mcmc_results.json').write_text(json.dumps(row,indent=2)); print(row,flush=True)
if __name__=='__main__':
    warmup(); x=np.array([[0.,0.],[1.,0.],[3.,0.]]); ix,ct=neighbors(x,x,2,True); p=calibrate(x,x,ix,ct,1.,.1,.005,True); p=augment(x,x,ix,ct,1.,.1,.005,p); eval_residual(x,x,np.ones(3),p,1.,.1); run()
