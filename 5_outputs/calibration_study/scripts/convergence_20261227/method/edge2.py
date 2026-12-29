"""From chain 24's last draw, same plain HMC (fixed step rule) under a given guard: does it climb out? edge2.py VALUE"""
exec(open("/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/edge.py").read().split("print(); s=q")[0]); print(); s=q["s"]
import time; rng=np.random.default_rng(0); x=q["X24"][-1].copy(); lp,g=lpg(x); e=.002; used=0; t=time.time(); H=[]; it=0
while used<5000:
    L=80; p=rng.standard_normal(n); H0=-lp+.5*p@p; y,gy=x.copy(),g; ok_=True
    for _ in range(L):
        p=p+.5*e*s*gy; y=y+e*s*p; ly,gy=lpg(y); used+=1
        if not np.isfinite(ly) or H0+ly-.5*p@p<-1000: ok_=False; break
        p=p+.5*e*s*gy
    a=min(1,np.exp(min(0,H0+ly-.5*p@p))) if ok_ else 0.
    if rng.random()<a: x,lp,g=y,ly,gy
    e=float(np.clip(e*np.exp(.5*(a-.8)),1e-7,.03)); it+=1; H.append((used,round(lp),float(f"{e:.2g}")))
print("  HMC from chain 24, (gradients, logp, step):",H[::max(1,len(H)//10)]+[H[-1]],round(time.time()-t),"s")
