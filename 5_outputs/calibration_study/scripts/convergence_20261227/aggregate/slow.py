"""Slowest directions of the loadings + difficulties (time-lagged component analysis), found on half the chains and timed on the other half; autocorrelation time of ordinary quantities for comparison."""
from common import *
from scipy.linalg import eigh
A=load("A"); D=load("D"); th=load("theta"); lp=np.load(W+"stats.npz")["logp"]
X=np.concatenate([np.asarray(A).reshape(49,1000,-1),np.asarray(D)],-1).astype(np.float64); X=(X-X.mean((0,1)))/X.std((0,1))
C=np.einsum("cdi,cdj->ij",X[:,::2],X[:,::2])/(49*500); w,V=np.linalg.eigh(C); V=V[:,::-1]; w=w[::-1]; print("PCA of standardised loadings+difficulties: share of variance, first 10",(w[:10]/w.sum()).round(3))
nPC=30; Y=(X@V[:,:nPC])/np.sqrt(w[:nPC])
def tica(Y,L):
    a=Y[:,:-L].reshape(-1,nPC); b=Y[:,L:].reshape(-1,nPC); C0=(a.T@a+b.T@b)/2/len(a); Ct=(a.T@b+b.T@a)/2/len(a); l,U=eigh(Ct,C0); o=np.argsort(-l); return l[o],U[:,o]
def acf(y,maxlag=600):   # y (C,S): autocorrelation around the pooled mean, chains pooled
    y=y-y.mean(); v=(y**2).mean(); n=y.shape[1]; f=np.fft.rfft(y,2*n,axis=1); g=np.fft.irfft(abs(f)**2,axis=1)[:,:maxlag]/(n-np.arange(maxlag)); return g.mean(0)/v
def times(y):
    r=acf(y); lag=np.arange(len(r)); cut=np.argmax(r<.05) if (r<.05).any() else len(r); tau=1+2*r[1:cut].sum(); return tau,r
def desc(n,y):
    tau,r=times(y); vm=y.mean(1).var(ddof=1)/y.var(); print(f"  {n:34s} integrated autocorrelation time {2*tau:5.0f} steps | rho at 200/400/1000 steps {r[100]:.2f}/{r[200]:.2f}/{r[500]:.2f} | variance of chain means / posterior variance {vm:.2f} -> effective draws per chain {1/vm:.1f}, pooled {49/vm:.0f}, MCSE {np.sqrt(vm/49):.3f} sd"); return tau
rng=np.random.default_rng(0); held={i:[] for i in range(6)}; L=100
for rep in range(10):
    p=rng.permutation(49); l,U=tica(Y[p[:25]],L); Z=Y[p[25:]]@U[:,:6]
    for i in range(6): z=Z[...,i]; r=acf(z); tau,_=times(z); held[i].append((l[i],r[L],2*tau,z.mean(1).var(ddof=1)/z.var()))
print("slow components (lag 200 steps): eigenvalue on the fitting half / on held-out chains, integrated time in steps, chain-mean variance share")
for i in range(6): h=np.array(held[i]); print(f"  component {i+1}: in-sample {h[:,0].mean():.2f}, held-out rho(200 steps) {h[:,1].mean():.2f} ± {h[:,1].std():.2f}, time {np.median(h[:,2]):.0f} steps, chain-mean variance / posterior variance {h[:,3].mean():.2f}")
l,U=tica(Y,L); Z=Y@U[:,:6]; Z*=np.sign((Z**3).mean((0,1))); np.save(W+"slow.npy",Z)
print("all 49 chains"); 
for i in range(6): desc(f"slow component {i+1}",Z[...,i])
G=np.einsum("cdi,cdf->if",Z[:,::5],X[:,::5])/(49*200); nm=[f"{b}|{k+1}" for b in bench for k in range(4)]+[f"{b}|D" for b in bench]
for i in range(4): o=np.argsort(-abs(G[i]))[:10]; print(f"  component {i+1} moves with:", ", ".join(f"{nm[j]} {G[i,j]:+.2f}" for j in o))
desc("log posterior",lp)
r=np.random.default_rng(1); 
for k in range(4):
    j=r.choice(951,60,replace=False); t=[times(np.asarray(th[:,:,q,k],np.float64))[0]*2 for q in j]; print(f"  abilities axis {k+1}, 60 at random: time median {np.median(t):.0f}, 95% {np.quantile(t,.95):.0f}, max {max(t):.0f} steps")
