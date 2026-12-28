import re; src=open("/private/tmp/claude-502/s/636559343959/scratchpad/calib/remain.py").read(); src=src[:src.index('print("ALL"')]; exec(src)
rng=np.random.default_rng(0); z=d.z.to_numpy(); d["heavy_b"]=np.where(d.bs>.5,"binomial > half","noise > half"); d["near"]=np.where(np.minimum(d.pred_mean,1-d.pred_mean)<.1,"edge","middle"); E=((d.z.abs()<.6745)-.5).sum()
print("== crossed"); 
for v,x in d.groupby(["role","heavy_b","near"]): print("  ",*[f"{q:18s}" for q in v],f"n {len(x):5d}",st(x.z),f"| {((x.z.abs()<.6745)-.5).sum()/E:+.0%}")
print("== between two levels, by the variant's number of scores")
for v,x in d[d.role=="between two levels"].groupby("nm"): print("  ",v,"n",len(x),st(x.z))
# gain in log score of a cross-fitted scale, over one overall scale
def scale(z,f,fold,prior=10):
    out=np.ones(len(z)); f=np.asarray(f)
    for h in np.unique(fold):
        tr=fold!=h; al=(z[tr]**2).mean(); s=pd.Series(z[tr]**2).groupby(f[tr]).agg(["sum","size"]); v=(s["sum"]+prior*al)/(s["size"]+prior); out[~tr]=np.sqrt(pd.Series(f[~tr]).map(v).fillna(al))
    return out
fr=d.rel.map({r:i for r,i in zip(d.rel.unique(),rng.integers(0,10,d.rel.nunique()))}).to_numpy(); fb=d.benchmark.map({r:i for r,i in zip(d.benchmark.unique(),rng.integers(0,10,d.benchmark.nunique()))}).to_numpy()
ls=lambda s:-np.log(s)-.5*(z/s)**2; base=ls(np.ones(len(z))); one=ls(scale(z,np.zeros(len(z)),fr)); print("== log-score gain of rescaling (nats): one overall scale",round((one-base).sum(),1))
for n,f,h in (("effort role",d.role,fr),("edge",d.edge,fr),("binomial share",d.bshare,fr),("benchmark",d.benchmark,fr),("release (from other benchmarks)",d.rel,fb)):
    g=ls(scale(z,f,h))-one; t=pd.Series(g).groupby(d.rel).sum().to_numpy(); print(f"   {n:32s} {g.sum():+.0f} +- {np.std([t[rng.integers(0,len(t),len(t))].sum() for _ in range(500)]):.0f}")
# scale learned from the sibling variants on the same benchmark
x=d[d["size"]>1]; k2=x.rel.astype(str)+"|"+x.benchmark; s=(x.z**2).groupby(k2); o=(s.transform("sum")-x.z**2)/(s.transform("size")-1); q=pd.qcut(o,4,labels=["quiet siblings","2","3","noisy siblings"]); print("== grouped scores, by the size of the errors of the same release's other variants on that benchmark")
for v,y in x.groupby(q): print("  ",f"{v:16s} n",len(y),st(y.z))
print("== shape if scales were normal mixtures: kurtosis",round(float((z**4).mean()/(z**2).mean()**2),2),"implied spread of the noise size (cv of variance)",round(float(np.sqrt(max((z**4).mean()/(z**2).mean()**2/3-1,0))),2))
y=np.load(S+"selfsim.npz"); w=norm.ppf(np.clip(y["u"],1/1600,1-1/1600)); print("   kurtosis on data simulated from the model",round(float((w**4).mean()/(w**2).mean()**2),2))
