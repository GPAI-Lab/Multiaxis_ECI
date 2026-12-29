import sys,numpy as np,pandas as pd,xarray as xr; from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; C={"rho":("share-ar:own","z_ng_"),"rho+kappa":("share-ar:own~1.985","z_it_"),"all three":("share-arn1:own~3.257+scale-relbench:0.367","z_ns_")}
for n,p in zip(("rho","rho+kappa","all three"),sys.argv[1:4]):
    try: L=xr.open_dataset(p,group="log_likelihood").obs; print(f"{n:10s} joint log-probability of the scores given the abilities {float(L.sum('obs_id' if 'obs_id' in L.dims else L.dims[-1]).mean()):.0f}")
    except Exception as e: print(n,repr(e)[:100])
    try: t=xr.open_dataset(p,group="sample_stats"); print("     steps per draw",round(float(t.n_steps.mean())))
    except Exception: pass
rng=np.random.default_rng(0)
for n,(c,f) in C.items():
    P=[]
    for i in range(3): z=np.load(f"{S}{f}{i}.npz"); l=z["LD"][[str(q) for q in z["conf"]].index(c),1].astype(float); w=np.exp(-l-(-l).max(0)); w/=w.sum(0); P.append((w*z["PI"][[str(q) for q in z["conf"]].index(c),1]).sum(0))
    k=z["keep"]; p=np.mean(P,0); d=pd.DataFrame(dict(z=norm.ppf(np.clip(p,1/1600,1-1/1600)),p=p,bs=z["bs"],rel=z["rel"],b=z["benchmark"],y=np.nan,pos=z["pos"].astype(float)))[k]; r=pd.factorize(d.rel)[0]; G=[np.flatnonzero(r==i) for i in range(r.max()+1)]
    B=[]; pv=d.p.to_numpy(); a=d.z.abs().to_numpy()
    for _ in range(400): j=np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]); B.append((pv[j].var(),(a[j]<.6745).mean(),(a[j]<1.645).mean()))
    q=np.quantile(B,[.05,.95],axis=0).round(4); key=d.rel.astype(str)+"|"+d.b; g=key.map(key.value_counts())>1; x=d[g]; kk=x.rel.astype(str)+"|"+x.b; s=(x.z**2).groupby(kk); o=(s.transform("sum")-x.z**2)/(s.transform("size")-1); qq=pd.qcut(o,4,labels=False)
    print(f"{n:10s} var {pv.var():.4f} {q[:,0]} | 50% {100*(a<.6745).mean():.1f} {100*q[:,1]} | 90% {100*(a<1.645).mean():.1f} {100*q[:,2]} | kurtosis {(d.z**4).mean()/(d.z**2).mean()**2:.2f} | below/above 98% {(d.z<-2.326).sum()}/{(d.z>2.326).sum()} | item sampling > half: 50% {100*(a[d.bs>.5]<.6745).mean():.1f} | sd by siblings' errors {[round(float((x.z[qq==i]**2).mean()**.5),2) for i in range(4)]}")
