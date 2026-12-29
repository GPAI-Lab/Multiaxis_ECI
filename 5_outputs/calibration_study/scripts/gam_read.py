"""gamma on top of rho^gap: same draws, each value of gamma with sigma_b re-adapted per benchmark (+-30%). gam_read.py NAME "c1,c2" REF G1 G2.. (files y_NAME_CHAIN_G.npz)"""
import sys,numpy as np,pandas as pd; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; DQ=.25; rng=np.random.default_rng(0); nm,cs,*G=sys.argv[1:]
def st(p): z=np.abs(norm.ppf(np.clip(p,1/1600,1-1/1600))); return f"var {p.var():.4f} c50 {(z<.6745).mean():.3f} c90 {(z<1.645).mean():.3f}"
def read(c,g,adapt):
    z=np.load(f"{S}y_{nm}_{c}_{g}.npz"); LD=z["LD"][1].astype(float); PI=z["PI"][1].astype(float); k=z["keep"]; b=pd.factorize(z["benchmark"])[0]; nb=b.max()+1; e,p=[],[]
    for j in range(3): l=-LD[j]; l=l-l.max(0); w=np.exp(l); w=np.minimum(w,w.mean(0)*np.sqrt(len(w))); w/=w.sum(0); e.append(np.log((w*np.exp(LD[j])).sum(0))); p.append((w*PI[j]).sum(0))
    e,p=np.array(e),np.array(p); s=np.stack([np.bincount(b,np.where(k,x,0),nb) for x in e])-np.array([1,0,1])[:,None]*DQ**2/(2*.2**2); cv=s[0]-2*s[1]+s[2]
    t=(np.where(cv<-1e-6,.5*(s[0]-s[2])/np.where(cv<-1e-6,cv,-1),np.sign(s[2]-s[0])).clip(-1.2,1.2) if adapt else np.zeros(nb))[b]; ip=lambda x:x[1]+t*(x[2]-x[0])/2+t*t*(x[0]-2*x[1]+x[2])/2
    return np.where(k,ip(e),0),ip(p).clip(0,1),z,float(np.exp(t[k]*DQ).mean())
for adapt in (0,1):
    R={g:[read(c,g,adapt) for c in cs.split(",")] for g in G}; z=R[G[0]][0][2]; k=z["keep"]; r=pd.factorize(z["rel"])[0]; y=None
    print(f"== {nm} chains {cs} | sigma_b {'re-adapted' if adapt else 'as in the trace'}")
    for g in G:
        E=np.mean([a[0] for a in R[g]],0); P=np.mean([a[1] for a in R[g]],0); E0=np.mean([a[0] for a in R[G[0]]],0); x=E-E0; h=np.bincount(r,x); se=np.std([h[rng.integers(0,len(h),len(h))].sum() for _ in range(1000)]); per=[round(float((a[0]-q[0]).sum()),1) for a,q in zip(R[g],R[G[0]])]
        print(f"  gamma {g:5s} LOO vs {G[0]} {x.sum():+6.1f} +- {se:.0f} per chain {per} | {st(P[k])} | mean scale {R[g][0][3]:.2f}")
