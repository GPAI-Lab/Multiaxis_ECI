"""Compare forms on the same draws: read10.py k1:0 a,link,... ; every form against share-ar:own of the tag 'a', sigma_b re-adapted per benchmark."""
import sys,numpy as np,pandas as pd; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; DQ=.25; k_,cs=sys.argv[1].split(":"); cs=cs.split("+"); tags=sys.argv[2].split(","); adapt=len(sys.argv)<4 or sys.argv[3]!="0"; rng=np.random.default_rng(0)
def read(z,i):
    LD=z["LD"][i].astype(float); PI=z["PI"][i].astype(float); k=z["keep"]; b=pd.factorize(z["benchmark"])[0]; nb=b.max()+1; e,p=[],[]
    for j in range(3): l=-LD[j]; l=l-l.max(0); w=np.exp(l); w=np.minimum(w,w.mean(0)*np.sqrt(len(w))); w/=w.sum(0); e.append(np.log((w*np.exp(LD[j])).sum(0))); p.append((w*PI[j]).sum(0))
    e,p=np.array(e),np.array(p); s=np.stack([np.bincount(b,np.where(k,x,0),nb) for x in e])-np.array([1,0,1])[:,None]*DQ**2/(2*.2**2); cv=s[0]-2*s[1]+s[2]
    t=(np.where(cv<-1e-6,.5*(s[0]-s[2])/np.where(cv<-1e-6,cv,-1),np.sign(s[2]-s[0])).clip(-1.2,1.2) if adapt else np.zeros(nb))[b]; ip=lambda x:x[1]+t*(x[2]-x[0])/2+t*t*(x[0]-2*x[1]+x[2])/2
    return ip(e),ip(p).clip(0,1),float(np.exp(t[k]*DQ).mean())
def st(p): z=np.abs(norm.ppf(np.clip(p,1/1600,1-1/1600))); return f"sd {np.sqrt((z**2).mean()):.2f} c50 {100*(z<.6745).mean():.1f} c90 {100*(z<1.645).mean():.1f}"
R={}
for t in tags:
    for c in cs:
        z=np.load(f"{S}v_{t}_{k_}_{c}.npz"); 
        for i,q in enumerate(z["conf"]): 
            if str(q)!="none" and (t==tags[0] or str(q)!="share-ar:own" or t in ("link","off6","off9") or "own" not in t and len(tags)==1): R.setdefault((t,str(q)),[]).append(read(z,i))
base=R[(tags[0],"share-ar:own")]; k=z["keep"]; r=pd.factorize(z["rel"])[0]; d=pd.DataFrame({c:z[c] for c in ("rel","benchmark","pos","bs")}); key=d.rel.astype(str)+"|"+d.benchmark; n=key.map(key.value_counts()); pos=d.pos.astype(float)
mid=((n>2)&(pos>pos.groupby(key).transform("min"))&(pos<pos.groupby(key).transform("max"))).to_numpy()&k; lone=(n==1).to_numpy()&k; G=[("mid",mid),("ends",k&~mid&~lone),("lone",lone)]
print(f"== {k_} chains {cs}, sigma_b {'re-adapted' if adapt else 'fixed'}, {k.sum()} scores, {mid.sum()} between two levels")
for (t,q),a in R.items():
    if len(a)<len(cs): continue
    x=np.where(k,np.mean([u[0]-v[0] for u,v in zip(a,base)],0),0); h=np.bincount(r,x); se=np.std([h[rng.integers(0,len(h),len(h))].sum() for _ in range(1000)]); P=np.mean([u[1] for u in a],0)
    print(f"{t:5s} {q:42s} {x.sum():+7.1f} +- {se:3.0f} "+" ".join(f"{l} {x[g].sum():+.0f}" for l,g in G)+f" | var {P[k].var():.4f} {st(P[k])} | mid {st(P[mid])} | scale {np.mean([u[2] for u in a]):.2f}")
