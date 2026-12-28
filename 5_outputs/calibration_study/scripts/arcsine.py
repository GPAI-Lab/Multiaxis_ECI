import numpy as np,pandas as pd
from scipy.special import expit,logit
rng=np.random.default_rng(0); n=400000
for s in (.03,.06,.12):
    for mu in (.5,.8,.95,.98):
        ph0=1/(4*s*s)-1; b=rng.beta(mu*ph0,(1-mu)*ph0,n); r=[f"base mean {b.mean():.3f} sd {b.std():.4f}"]
        for name in ("logit","arcsin"):
            rho=.3; z=np.sqrt(rho)*s*rng.standard_normal(n); a=np.arcsin(np.sqrt(mu))+z; m=expit(logit(mu)+4*z) if name=="logit" else np.sin(a)**2
            m=np.clip(m,1e-9,1-1e-9); ph=1/(4*(1-rho)*s*s)-1; y,y2=(np.clip(rng.beta(m*ph,(1-m)*ph),0,1) for _ in range(2)); r.append(f"{name}: mean {y.mean():.3f} sd ratio {y.std()/b.std():.3f} corr {np.corrcoef(y,y2)[0,1]:.2f} folded {((a<0)|(a>np.pi/2)).mean()*100 if name=='arcsin' else 0:.2f}%")
        print("sigma",s,"mu",mu,"|"," | ".join(r))
