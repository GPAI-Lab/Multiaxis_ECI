"""Does the calibration read depend on the number of draws used to correct the shared parameters? Pooled chains of one mode, random subsets."""
import sys,numpy as np; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; rng=np.random.default_rng(0)
for a in sys.argv[1:]:
    lab,conf,fs=a.split("|"); L,Q=[],[]
    for x in fs.split(","):
        q=np.load(S+x+".npz"); i=[str(c) for c in q["conf"]].index(conf); L.append(q["LD"][i,1].astype(float)); Q.append(q["PI"][i,1].astype(float)); k=q["keep"]
    L,Q=np.concatenate(L)[:,k],np.concatenate(Q)[:,k]; n=len(L); s=L.std(0); print(f"== {lab}: {n} draws; sd of log p(y) over the draws: median {np.median(s):.2f}, 90% {np.quantile(s,.9):.2f}, 99% {np.quantile(s,.99):.2f}")
    def p(ix): w=-L[ix]; w=np.exp(w-w.max(0)); w/=w.sum(0); return (w*Q[ix]).sum(0)
    def st(P): z=np.abs(norm.ppf(np.clip(P,1/1600,1-1/1600))); return np.array([P.var(),(z<.6745).mean(),(z<1.645).mean()])
    print("   not reweighted",st(Q.mean(0)).round(4))
    for m in [t for t in (5,10,20,40,80,160,320,640) if t<n]+[n]:
        r=np.mean([st(p(rng.choice(n,m,replace=False))) for _ in range(1 if m==n else 12)],0); print(f"   {m:4d} draws",r.round(4))
    P=p(np.arange(n))
    for lo,hi in ((0,.1),(.1,.2),(.2,.4),(.4,9)):
        g=(s>=lo)&(s<hi); print(f"   sd of log p {lo}-{hi}: n {g.sum()}",st(P[g]).round(3),"not reweighted",st(Q[:,g].mean(0)).round(3))
