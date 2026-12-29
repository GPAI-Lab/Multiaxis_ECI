"""Time-lagged independent components on aligned features, fitted on half the chains and judged on the other half."""
import numpy as np, scipy.linalg as sl
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
Z=np.load(O+"core.npz"); ok=np.array([c for c in range(50) if c!=24]); bench=Z["bench"]
def rh(x):
    n=x.shape[1]//2; y=np.concatenate([x[:,:n],x[:,n:2*n]],0); W=y.var(1,ddof=1).mean(0); B=y.mean(1).var(0,ddof=1); return np.sqrt((W*(n-1)/n+B)/W)
F=[];N=[]
for k in range(4):
    F.append(Z["A"][ok][...,k]); N+=[f"A{k+1} {b}" for b in bench]
F.append(Z["D"][ok]); N+=[f"D {b}" for b in bench]
F.append(np.log(Z["sigma_b"][ok])); N+=[f"ls {b}" for b in bench]
for v in ["tau_A_normal","tau_CD","lin_offset_sd","noise_kappa","noise_rho","noise_tau","sigma_b_mu","sigma_b_tau","effort_token_slope"]:
    x=Z[v][ok]; F.append((np.log(x) if "tau" in v or "sd" in v else x)[...,None]); N.append(v)
for v in ["lin_drift","lin_spread","theta_skew_alpha","variant_base_mu","effort_dir"]:
    F.append(Z[v][ok]); N+=[f"{v}{k+1}" for k in range(4)]
X=np.concatenate(F,-1).astype(float); N=np.array(N); X=X-X.mean((0,1)); X/=X.std((0,1)); print(X.shape)
rng=np.random.default_rng(0); p=rng.permutation(len(ok)); tr,te=p[:25],p[25:]
def fit(ch,lag,npc):
    x=X[ch]; C=np.einsum("cdi,cdj->ij",x,x)/x[...,0].size; w,V=np.linalg.eigh(C); V=V[:,::-1][:,:npc]/np.sqrt(w[::-1][:npc]); y=x@V
    a,b=y[:,:-lag],y[:,lag:]; c=np.einsum("cdi,cdj->ij",a,b); c=(c+c.T)/2; c0=np.einsum("cdi,cdj->ij",a,a)+np.einsum("cdi,cdj->ij",b,b); l,U=sl.eigh(c,c0/2); return V@U[:,::-1],l[::-1]
def auto(s,l): s=s-s.mean(); return (s[:,l:]*s[:,:-l]).mean()/s.var()
for lag in (25,100):
    for npc in (60,150):
        Wm,l=fit(tr,lag,npc); s=X[te]@Wm[:,:8]
        print("lag",lag,"npc",npc,"train eig",l[:8].round(2),"held-out autocorr",[round(float(auto(s[...,j],lag)),2) for j in range(8)],"held-out rhat",rh(s)[:8].round(2))
Wm,l=fit(np.arange(len(ok)),50,100); S=X@Wm[:,:10]; S/=S.std((0,1)); np.save(O+"tic.npy",S)
for j in range(8):
    s=S[...,j]; cor=(X*s[...,None]).mean((0,1)); i=np.argsort(-abs(cor))[:9]
    h,_=np.histogram(s,bins=np.linspace(-3.5,3.5,29),density=True); 
    print(f"\nTIC{j+1} rhat {rh(s):.2f} autocorr at 20/100/400/800 iterations",[round(float(auto(s,q)),2) for q in (10,50,200,400)],"between-chain share of var",round(float(s.mean(1).var()),2))
    print("  loads on",[(str(N[a]),round(float(cor[a]),2)) for a in i]); print("  histogram",(h*100).round(0).astype(int).tolist())
