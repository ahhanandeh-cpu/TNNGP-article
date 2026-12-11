"""Bayesian response-Vecchia pilot with exact predecessor search and fixed training partition."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import numpy as np, time, json, sys, resource
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from pathlib import Path
from numba import njit
@njit(cache=True)
def factors(d,dd,mask,t,tt,v):
 n,k=d.shape; b=np.zeros((n,k)); f=np.ones(n); phi,r=np.exp(v)
 for i in range(n):
  L=np.zeros((k,k)); w=np.zeros(k)
  for a in range(k):
   if not mask[i,a]: L[a,a]=1.; continue
   for c in range(a+1):
    if not mask[i,c]: continue
    x=np.exp(-dd[i,a,c]/phi)*tt[i,a,c]+(r if a==c else 0.)
    for h in range(c): x-=L[a,h]*L[c,h]
    if a==c: L[a,c]=np.sqrt(x)
    else: L[a,c]=x/L[c,c]
   x=np.exp(-d[i,a]/phi)*t[i,a]
   for c in range(a): x-=L[a,c]*w[c]
   w[a]=x/L[a,a]
  for a in range(k-1,-1,-1):
   x=w[a]
   for c in range(a+1,k): x-=L[c,a]*b[i,c]
   b[i,a]=x/L[a,a]
  f[i]=1+r-np.sum(w*w)
 return b,f

def geo(x,z,k,radius,taper,train):
 n=len(x); ix=np.zeros((len(z),k),int); mask=np.zeros_like(ix,bool); tree=cKDTree(x)
 if train:
  pending=np.arange(1,n); q=min(n,32)
  while len(pending):
   d,i=tree.query(x[pending],k=q); new=[]
   for row,j in enumerate(pending):
    a=i[row][(i[row]<j)&(d[row]<radius)][:k]
    if len(a)<min(k,j) and q<n and d[row,-1]<radius: new.append(j); continue
    ix[j,:len(a)]=a; mask[j,:len(a)]=1
   pending=np.array(new,int); q=min(n,q*2)
 else:
  d,i=tree.query(z,k=k); ix[:]=i; mask[:]=d<radius
 a=x[ix]; d=np.linalg.norm(z[:,None]-a,axis=2); dd=np.linalg.norm(a[:,:,None]-a[:,None,:,:],axis=3)
 def T(h):
  u=h/radius; return np.maximum(1-u,0)**4*(1+4*u) if taper else np.ones_like(h)
 return ix,(d,dd,mask,T(d),T(dd))

def fit(x,y,H,xt,Ht,mode,seed,steps,gamma):
 rng=np.random.default_rng(seed); n,p=H.shape; rad=gamma if mode!='plain' else np.inf; start=time.perf_counter()
 ix,g=geo(x,x,10,rad,mode=='taper',True); it,gt=geo(x,xt,10,rad,mode=='taper',False); yy=y[ix]; hh=H[ix]; yt=y[it]; ht=H[it]; a=2+n/2; center=np.log([12,.1])
 def evaluate(v):
  b,f=factors(*g,v); wy=y-np.sum(b*yy,axis=1); wh=H-np.einsum('nk,nkp->np',b,hh); w=1/f; A=wh.T@(wh*w[:,None])+np.eye(p)/100; B=wh.T@(wy*w); V=np.linalg.inv(A); mu=V@B; s=1+.5*(np.dot(w,wy*wy)-B@mu)
  lp=-.5*np.log(f).sum()-.5*np.linalg.slogdet(A)[1]-a*np.log(s)-.5*np.sum(((v-center)/1.5)**2)
  return lp,mu,V,s
 v0=minimize(lambda v:-evaluate(v)[0],center,method='Nelder-Mead',options={'maxiter':100}).x; draws=[]; pred=[]; acc=[]
 # local numerical Hessian for correlated proposals; fixed before sampling
 eps=.015; I=np.eye(2)*eps; base=evaluate(v0)[0]; Hess=np.empty((2,2))
 for a0 in range(2): Hess[a0,a0]=-(evaluate(v0+I[a0])[0]+evaluate(v0-I[a0])[0]-2*base)/eps**2
 Hess[0,1]=Hess[1,0]=-(evaluate(v0+I[0]+I[1])[0]-evaluate(v0+I[0]-I[1])[0]-evaluate(v0-I[0]+I[1])[0]+evaluate(v0-I[0]-I[1])[0])/(4*eps**2)
 eig,vec=np.linalg.eigh(Hess); propcov=(vec*(1/np.maximum(eig,0.1)))@vec.T*2.38**2/2
 for chain in range(2):
  v=v0+rng.normal(0,.07,2); ev=evaluate(v); accepted=0; D=[]; prop=np.array([.055,.07])*np.sqrt(10000/n)
  for i in range(steps):
   u=v+rng.multivariate_normal(np.zeros(2),propcov); eu=evaluate(u)
   if np.log(rng.random())<eu[0]-ev[0]: v,ev=u,eu; accepted+=1
   if i>=steps//2 and i%3==0:
    _,mu,V,s=ev; sig=s/rng.gamma(a); beta=rng.multivariate_normal(mu,sig*V); phi,r=np.exp(v); D.append([phi,sig,sig*r,*beta]); b,f=factors(*gt,v); m=Ht@beta+np.sum(b*(yt-np.einsum('nkp,p->nk',ht,beta)),axis=1); pred.append(m+rng.normal(size=len(xt))*np.sqrt(sig*f))
  draws.append(D); acc.append(accepted/steps)
 D=np.array(draws); W=D.var(axis=1,ddof=1).mean(axis=0); B=D.shape[1]*D.mean(axis=1).var(axis=0,ddof=1); rh=np.sqrt(((D.shape[1]-1)*W/D.shape[1]+B/D.shape[1])/W); mask=g[2][:,:,None]&g[2][:,None,:]
 return np.array(pred),dict(n=n,mean=D.mean(axis=(0,1)).tolist(),lo=np.quantile(D,.025,axis=(0,1)).tolist(),hi=np.quantile(D,.975,axis=(0,1)).tolist(),rhat=rh.tolist(),accept=acc,local_zero=float(((g[4]==0)&mask).sum()/mask.sum()),neighbors=float(g[2].sum(axis=1).mean()),seconds=time.perf_counter()-start)

def experiment(x,y,H,seed,steps,gamma):
 rng=np.random.default_rng(seed); ids=rng.permutation(len(y)); n=int(.8*len(y)); tr,te=ids[:n],ids[n:]; X,Y,H1=x[tr],y[tr],H[tr]; XT,YT,H2=x[te],y[te],H[te]; e=Y-H1@np.linalg.lstsq(H1,Y,rcond=None)[0]; scores=[]
 for a in range(2):
  c=np.median(X[:,a]); m=X[:,a]<=c; scores.append((abs(np.log((np.var(e[m])+1e-8)/(np.var(e[~m])+1e-8))),a,c))
 # Detect a covariance break from nearby pairs across a candidate boundary.
 pairs=cKDTree(X).query_pairs(2.0,output_type='ndarray'); delta=(e[pairs[:,0]]-e[pairs[:,1]])**2 if len(pairs) else np.array([]); scored=[]
 for varscore,a,c in scores:
  across=(X[pairs[:,0],a]<=c)!=(X[pairs[:,1],a]<=c)
  near=(np.abs(X[pairs[:,0],a]-c)<=2)&(np.abs(X[pairs[:,1],a]-c)<=2)
  cross=delta[across&near]; within=delta[(~across)&near]
  jump=np.log((np.mean(cross)+1e-8)/(np.mean(within)+1e-8)) if len(cross)>=20 and len(within)>=20 else 0.
  scored.append((max(varscore/0.7,jump/np.log(2)),a,c))
 score,a,c=max(scored); split=(a,float(c)) if score>1 else None; out=[]
 for name,part,mode in [('Global NNGP',False,'plain'),('Partition NNGP',True,'plain'),('Partition radial',True,'radial'),('Partition tapered',True,'taper')]:
  t=time.perf_counter(); groups=[(np.ones(n,bool),np.ones(len(te),bool))]
  if part and split: groups=[(X[:,a]<=c,XT[:,a]<=c),(X[:,a]>c,XT[:,a]>c)]
  pred=None; regions=[]
  for j,(g,q) in enumerate(groups):
   pr,res=fit(X[g],Y[g],H1[g],XT[q],H2[q],mode,seed+17*j,steps,gamma); regions.append(res)
   if pred is None: pred=np.empty((len(pr),len(te)))
   pred[:,q]=pr
  m=pred.mean(axis=0); lo,hi=np.quantile(pred,[.025,.975],axis=0); S=len(pred); crps=np.mean(np.mean(abs(pred-YT),axis=0)-np.sum((2*np.arange(1,S+1)-S-1)[:,None]*np.sort(pred,axis=0),axis=0)/S**2)
  row=dict(model=name,n_train=n,n_test=len(te),rmspe=float(np.sqrt(np.mean((m-YT)**2))),coverage=float(np.mean((YT>=lo)&(YT<=hi))),width=float(np.mean(hi-lo)),crps=float(crps),seconds=time.perf_counter()-t,regions=regions,peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,split=split); out.append(row); print(name,row['rmspe'],row['coverage'],row['seconds'],flush=True)
 return out

def simulate(n,seed,nonstat):
 rng=np.random.default_rng(seed); size=256 if n<=65536 else 512; grid=np.arange(size)*100/size; xy=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1); M=4*size; d=np.minimum(np.arange(M),M-np.arange(M))*100/size; dist=np.hypot(d[:,None],d[None,:]); fs=[]
 for sig,phi in ([(1,6),(2,20)] if nonstat else [(1,12)]):
  eig=np.fft.fft2(sig*np.exp(-dist/phi)).real
  if eig.min()<-1e-8: raise ValueError(eig.min())
  fs.append(np.fft.ifft2(np.sqrt(np.maximum(eig,0))*np.fft.fft2(rng.normal(size=(M,M)))).real[:size,:size])
 y=fs[0].copy()
 if nonstat: y[size//2:]=fs[1][size//2:]
 ix=rng.choice(size*size,n,replace=False); return xy.reshape(-1,2)[ix],y.ravel()[ix]+rng.normal(0,np.sqrt(.1),n),np.ones((n,1))

if __name__=='__main__':
 steps=int(os.environ.get('STEPS','360')); dest=Path(__file__).parent; results={}; factors(np.zeros((1,1)),np.zeros((1,1,1)),np.zeros((1,1),bool),np.ones((1,1)),np.ones((1,1,1)),np.array([1.,-2.]))
 if len(sys.argv)>1:
  import pandas as pd
  df=pd.read_csv(sys.argv[1]).dropna(subset=['longitude','latitude','median_house_value','median_income']); x=df[['longitude','latitude']].to_numpy(); x[:,0]*=np.cos(np.deg2rad(37)); x=(x-x.min(axis=0))*10; y=np.log(df.median_house_value.to_numpy())-12; H=np.column_stack([np.ones(len(y)),np.log(df.median_income.to_numpy())]); results['California housing']=experiment(x,y,H,20261205,steps,5.); (dest/'real_results.json').write_text(json.dumps(results,indent=2))
 else:
  for n,nonstat in [(3000,False),(12500,True),(50000,True)]:
   key=f'{n}_'+('nonstationary' if nonstat else 'stationary'); results[key]=experiment(*simulate(n,20261204,nonstat),20261205,steps if n<50000 else 180,35.); (dest/'new_results.json').write_text(json.dumps(results,indent=2))
