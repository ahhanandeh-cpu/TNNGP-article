"""Matched dense versus block factorization for the identical local tapered model."""
from residual_benchmark import *
@njit(cache=True)
def dense_solve(A,c,a):
    m=len(c); L=np.empty((m,m)); w=np.empty(m); b=np.empty(m)
    for i in range(m):
        for j in range(i+1):
            z=A[i,j]
            for h in range(j): z-=L[i,h]*L[j,h]
            L[i,j]=np.sqrt(z) if i==j else z/L[j,j]
        z=c[i]
        for h in range(i): z-=L[i,h]*w[h]
        w[i]=z/L[i,i]
    for i in range(m-1,-1,-1):
        z=w[i]
        for h in range(i+1,m): z-=L[h,i]*b[h]
        b[i]=z/L[i,i]
    return b,a-np.dot(w,w)
@njit(cache=True)
def batch(D,d,kind,block,labels):
    n,k=d.shape; out=np.empty((n,k)); f=np.empty(n)
    for i in range(n):
        # each group is preordered; gamma selected so between-cluster distance > gamma
        ids=np.arange(k); cuts=np.array([0,k//2,k]); g=1.0; a=1.1
        if kind==0:
            if block: out[i],f[i]=coeff(d[i],D[i],ids,cuts,g,1.,.1,k)
            else: out[i],f[i]=coeff(d[i],D[i],ids,np.array([0,k]),g,1.,.1,k)
        else:
            if block: out[i],f[i]=residual_coeff(d[i],D[i],ids,cuts,1.,.1,k)
            else:
                c=np.exp(-d[i]); A=np.empty((k,k))
                for j in range(k):
                    for h in range(k): A[j,h]=np.exp(-D[i,j,h])+(.1 if j==h else 0.) if labels[j]==labels[h] else c[j]*c[h]/a
                out[i],f[i]=dense_solve(A,c,a)
    return out,f
if __name__=='__main__':
    out=[]; rng=np.random.default_rng(992); n=1000
    for k in [20,30,50,100]:
        x=np.concatenate([rng.uniform([-.72,-.02],[-.68,.02],(n,k//2,2)),rng.uniform([.68,-.02],[.72,.02],(n,k-k//2,2))],axis=1); d=np.linalg.norm(x,axis=2); D=np.linalg.norm(x[:,:,None,:]-x[:,None,:,:],axis=3); labels=np.arange(k)>=k//2
        for kind in [0,1]:
            a,f=batch(D,d,kind,False,labels); b,g=batch(D,d,kind,True,labels); err=float(max(np.max(abs(a-b)),np.max(abs(f-g)))); assert err<1e-9; row=dict(k=k,kind='Wendland' if kind==0 else 'Residual block',max_abs_error=err,n=n)
            for block in [False,True]:
                tm=[]
                for rep in range(5):
                    t=time.perf_counter(); batch(D,d,kind,block,labels); tm.append(time.perf_counter()-t)
                row['block_s' if block else 'dense_s']=float(np.median(tm))
            out.append(row); print(row,flush=True)
        (BASE/'solver_results.json').write_text(json.dumps(out,indent=2))
