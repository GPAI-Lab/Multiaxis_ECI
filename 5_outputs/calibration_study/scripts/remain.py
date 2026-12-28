"""What is left of the miscalibration in a fit read by noise_alts8: by type of score, then what a cross-fitted rescaling by each factor repairs.
remain.py CONF RESIDUALS_CSV file1,file2"""
import sys,numpy as np,pandas as pd; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; conf,res,fs=sys.argv[1:4]; P=[]
for x in fs.split(","):
    q=np.load(S+x+".npz"); i=[str(c) for c in q["conf"]].index(conf); l=q["LD"][i,1].astype(float); w=-l; w=np.exp(w-w.max(0)); w=np.minimum(w,w.mean(0)*np.sqrt(len(w))); w/=w.sum(0); P.append((w*q["PI"][i,1]).sum(0))
k=q["keep"]; d=pd.DataFrame({c:q[c] for c in ("model","benchmark","rel","pos","avg","bs","N","cens")}); d["p"]=np.mean(P,0); d=d[k].reset_index(drop=True)
m=pd.read_csv(res)[["model","benchmark","pred_mean"]].drop_duplicates(["model","benchmark"]); d=d.merge(m,on=["model","benchmark"],how="left")
d["z"]=norm.ppf(np.clip(d.p,1/1600,1-1/1600)); key=d.rel.astype(str)+"|"+d.benchmark; d["size"]=key.map(key.value_counts()); pos=d.pos.astype(float); g=pos.groupby(key)
d["role"]=np.where(d["size"]==1,"lone",np.where((pos>g.transform("min"))&(pos<g.transform("max")),"between two levels","end of a group")); d["edge"]=pd.cut(np.minimum(d.pred_mean,1-d.pred_mean),[-1,.05,.1,.2,.35,.51]).astype(str)
d["nb"]=pd.cut(d.benchmark.map(d.benchmark.value_counts()),[0,20,50,100,1000]).astype(str); d["nm"]=pd.cut(d.model.map(d.model.value_counts()),[0,3,8,20,200]).astype(str); d["kind"]=np.where(d.N>0,"items","continuous"); d["bshare"]=pd.cut(d.bs,[-1,.001,.2,.5,1.01]).astype(str)
def st(z): a=np.abs(z); return f"sd {np.sqrt((z**2).mean()):.2f} var {norm.cdf(z).var():.4f} c50 {(a<.6745).mean():.3f} c90 {(a<1.645).mean():.3f} c98 {(a<2.326).mean():.3f}"
print("ALL",len(d),st(d.z)); T=((d.z.abs()<.6745)-.5).sum()
for c in ("role","edge","kind","bshare","avg","nb","nm"):
    print("--",c)
    for v,x in d.groupby(c): print(f"   {str(v):20s} n {len(x):5d} {st(x.z)} | share of the 50% excess {((x.z.abs()<.6745)-.5).sum()/T:+.0%}")
rng=np.random.default_rng(0)
def scale(z,f,fold,prior=10):
    """cross-fitted sd of z per level of f, shrunk to the overall one"""
    out=np.ones(len(z)); f=np.asarray(f)
    for h in np.unique(fold):
        tr=fold!=h; al=(z[tr]**2).mean(); s=pd.Series(z[tr]**2).groupby(f[tr]).agg(["sum","size"]); v=(s["sum"]+prior*al)/(s["size"]+prior); out[~tr]=np.sqrt(pd.Series(f[~tr]).map(v).fillna(al))
    return out
fr=pd.Series(d.rel).map({r:i for r,i in zip(d.rel.unique(),rng.integers(0,10,d.rel.nunique()))}).to_numpy(); fb=d.benchmark.map({r:i for r,i in zip(d.benchmark.unique(),rng.integers(0,10,d.benchmark.nunique()))}).to_numpy(); rnd=rng.integers(0,10,len(d))
z=d.z.to_numpy(); print("-- rescaled (cross-fitted)"); print("   one scale      ",st(z/scale(z,np.zeros(len(z)),fr)))
F={"role":(d.role,fr),"edge":(d.edge,fr),"binomial share":(d.bshare,fr),"benchmark":(d.benchmark,fr),"release":(d.rel,fb),"model size":(d.nm,fr)}
for n,(f,h) in F.items(): print(f"   {n:15s}",st(z/scale(z,f,h)))
y=z.copy()
for n,(f,h) in F.items(): y=y/scale(y,f,h)
print("   all of them    ",st(y))
def kl(z): a=np.abs(z/np.sqrt((z**2).mean())); return f"kurtosis {((z-z.mean())**4).mean()/z.var()**2:.2f}"
print("shape:",kl(z),"after",kl(y)); 
q=d[d["size"]>1].assign(a=np.log(np.maximum(np.abs(z[d["size"]>1]),.05)))
e=np.log(np.maximum(np.abs(y),.05)); 
def icc(v,f): 
    v=v-v.mean(); s=pd.Series(v).groupby(np.asarray(f)); n=s.size(); t=s.sum(); return ((t**2-pd.Series(v**2).groupby(np.asarray(f)).sum()).sum()/(n*(n-1)).sum())/v.var()
print("do large errors come together? corr of log|z|: same release x benchmark",round(icc(np.log(np.maximum(np.abs(z),.05)),key),3),"same release",round(icc(np.log(np.maximum(np.abs(z),.05)),d.rel),3),"same benchmark",round(icc(np.log(np.maximum(np.abs(z),.05)),d.benchmark),3))
