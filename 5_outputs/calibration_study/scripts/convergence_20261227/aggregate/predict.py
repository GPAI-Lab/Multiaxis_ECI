"""Pooled error for longer chains or more chains: non-negative mix of exponentials fitted to each quantity's pooled autocorrelation, checked against the observed spread of chain means at shorter windows."""
from common import *
from scipy.optimize import nnls
from slow_acf import acf
TAU=np.array([4,12,40,120,400,1200,3000,6000.])      # steps
g=lambda u:2*(u-1+np.exp(-u))/u**2
lag=np.arange(0,601); X=np.exp(-2*lag[:,None]/TAU)
def fit(y):   # y (49,1000)
    r=acf(y,601); w,_=nnls(X,r); return w/w.sum()
VT=lambda w,T:(w*g(T/TAU)).sum()
def obs(y,n): z=y[:,:1000//n*n].reshape(49,-1,n).mean(2); return ((z-y.mean())**2).mean()/y.var()   # variance of window means (n saved draws), pooled centre
rng=np.random.default_rng(0); th=load("theta"); A=load("A"); D=load("D"); d,fl,bn,_=get_data(); mi,bi=np.asarray(d.model_idx),np.asarray(d.bench_idx); Z=np.load(W+"slow.npy")
Q={}
full=pickle.load(open(W+"full.pkl","rb")); P_=[rng.choice([model.index(m) for m in full["cand"][k]],60,replace=False) for k in range(4)]
for k in range(4): Q[f"abilities axis {k+1} (candidates)"]=np.asarray(th[:,:,P_[k],k],np.float64)
rn=[np.asarray(th[:,:,rng.choice(951,60,replace=False),k],np.float64) for k in range(4)]
Q["loadings (share>0.2)"]=np.concatenate([np.asarray(A[:,:,(ref[:,k]**2/(ref**2).sum(1))>.2,k],np.float64) for k in range(4)],-1)
Q["difficulties"]=np.asarray(D,np.float64); s=rng.choice(d.n_obs,150,replace=False); Q["linear predictors (observed)"]=np.einsum("cdnk,cdnk->cdn",np.asarray(th[:,:,mi[s]]),A[:,:,bi[s]])-np.asarray(D[:,:,bi[s]],np.float64)
for i in range(3): Q[f"slow component {i+1}"]=Z[...,i:i+1]
Ts=[2000,4000,8000,20000]; rows=[]
print("check, mean over quantities: predicted / observed variance share of window means at 200, 1000, 2000 steps")
for n,x in Q.items():
    w=np.array([fit(x[...,j]) for j in range(x.shape[-1])]); V={T:np.array([VT(a,T) for a in w]) for T in [200,1000]+Ts}; o={T:np.array([obs(x[...,j],T//2) for j in range(x.shape[-1])]) for T in (200,1000,2000)}
    print(f"  {n:34s}",[f"{V[T].mean():.3f}/{o[T].mean():.3f}" for T in (200,1000,2000)])
    for T in Ts:
        v=V[T]; e=np.sqrt(v/49); rh=np.sqrt(1/(1-np.minimum(v,.999))); nc=49*(2000+T)/4000; em=np.sqrt(V[2000]/nc)
        rows.append([n,T//2000,f"{(2000+T)/4000:.2f}",round(nc),f"{np.median(rh):.2f}/{np.quantile(rh,.95):.2f}",f"{np.median(e):.3f}/{np.quantile(e,.95):.3f}",f"{np.median(em):.3f}/{np.quantile(em,.95):.3f}",f"{np.median(49/v):.0f}"])
print(pd.DataFrame(rows,columns=["quantity","kept x","cost x","chains at same cost","r-hat 50/95%","error 49 longer chains 50/95%","error more 2000-step chains 50/95%","pooled ESS, longer"]).to_string(index=False))
st=np.load(W+"stats.npz"); print("gradient steps per kept step: mean",st["n_steps"].mean().round(0),"per chain 5/50/95%",np.quantile(st["n_steps"].mean(1),[.05,.5,.95]).round(0),"| depth 10 reached",st["maxdepth_reached"].mean().round(3),"| divergences",st["diverging"].sum())
