"""Correlation of the errors of two effort variants of a release on a benchmark, by distance between the effort levels. Errors of the
gamma fit without rho (posterior mean), standardized by the own-noise + binomial sd."""
import numpy as np, pandas as pd, xarray as xr, warnings; warnings.filterwarnings("ignore")
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"; C=pd.read_pickle(S+"/resid_cov2.pkl")
p=xr.open_dataset("5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma.nc",group="posterior").isel(draw=slice(None,None,10)).stack(s=("chain","draw"))
bn=[str(x) for x in p.bench.values]; mn=[str(x) for x in p.model.values]; b=C.benchmark.map({x:i for i,x in enumerate(bn)}).to_numpy(); m=C.model.map({x:i for i,x in enumerate(mn)}).to_numpy()
get=lambda v,*d:p[v].transpose(*d,"s",...).values.reshape(*[p.sizes[x] for x in d],p.sizes["s"])
A,D,dd,sb,th=get("A","bench"),get("D","bench"),get("ceiling_d","bench"),get("sigma_b","bench"),get("theta","model"); c=C.c.to_numpy()[:,None]; ga=p.noise_gamma.values
mu=c+(dd[b]-c)/(1+np.exp(-(A[b]*th[m]-D[b]))); v4=np.clip(4*mu*(1-mu),4e-4,None); N=C.N.to_numpy()[:,None]; V=(sb[b]*v4**ga)**2+np.where(N>0,mu*(1-mu)/np.where(N>0,N,1),0)
C["r"]=(C.y-mu.mean(1))/np.sqrt(V.mean(1)); C["own"]=((sb[b]*v4**ga)**2/V).mean(1); C["rank"]=C.effort.map({"minimal":0,"low":1,"medium":2,"high":3,"xhigh":4,"max":5}); d=C[C.keep&(C["size"]>1)]; ms=(C.r[C.keep]**2).mean()
P=d.merge(d,on=["rel","benchmark"]); P=P[P.model_x<P.model_y]; P["dist"]=(P.rank_x-P.rank_y).abs(); P["x"]=P.r_x*P.r_y/ms; P["den"]=np.sqrt(P.own_x*P.own_y); R=pd.factorize(P.rel)[0]; rng=np.random.default_rng(0); W=[np.bincount(rng.integers(0,R.max()+1,R.max()+1),minlength=R.max()+1)[R] for _ in range(400)]
def out(t,k): x,q=P.x.to_numpy(),P.den.to_numpy(); B=[(w*k*x).sum()/(w*k*q).sum() for w in W]; print(f"{t:34s} pairs {k.sum():5d} releases {P.rel[k].nunique():3d}  share of own noise in common {x[k].sum()/q[k].sum():.2f} [{np.nanquantile(B,.05):.2f} {np.nanquantile(B,.95):.2f}]")





same=(P.source_x==P.source_y).to_numpy(); feed=(P.feed_x==P.feed_y).to_numpy(); D_=P["dist"].to_numpy()
print("pairs same source",same.mean().round(2),"same feed",feed.mean().round(2))
for t,k in (("same source",same),("other source",~same),("same source, both effort",same&np.isfinite(D_)),("other source, both effort",~same&np.isfinite(D_))): out(t,k)
for i in (1,2,3): out(f"same source, {i}{'+' if i==3 else ''} apart",same&((D_==i) if i<3 else D_>=3))
for i in (1,2,3): out(f"other source, {i}{'+' if i==3 else ''} apart",~same&((D_==i) if i<3 else D_>=3))
out("same source, no level for one",same&np.isnan(D_)); out("other source, no level for one",~same&np.isnan(D_))
o=P[["rel","benchmark"]].apply(tuple,axis=1); big=P.size_x.to_numpy()>=4
for t,k in (("2-3 variants",~big),("4+ variants",big)):
    for u,s in (("same source",same),("other source",~same)): out(t+", "+u,k&s)
