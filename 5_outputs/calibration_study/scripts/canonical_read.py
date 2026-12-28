import warnings; warnings.filterwarnings("ignore")
import arviz as az, numpy as np, glob, os, json, sys
new=glob.glob("../traces_backup/canonical_20261215_refit/5_outputs/data20261215/canonical_humanmerge/*.nc")
old=glob.glob("5_outputs/data20261215/canonical_humanmerge/*.nc")+glob.glob("../traces_backup/*canonical*20261215*.nc")
for f in new+old:
    print("==",f,round(os.path.getsize(f)/1e6),"MB")
    t=az.from_netcdf(f); p=t.posterior; print("  ",dict(p.sizes)); v=[x for x in p.data_vars if p[x].size/p.sizes["chain"]/p.sizes["draw"]<3000]
    s=az.summary(t,var_names=v,kind="diagnostics"); print("   max rhat",s.r_hat.max(),"n>1.01",int((s.r_hat>1.01).sum()),"of",len(s),"min ess bulk/tail",s.ess_bulk.min(),s.ess_tail.min(),"div",int(t.sample_stats.diverging.sum()))
    print(s.sort_values("r_hat",ascending=False).head(6)[["r_hat","ess_bulk","ess_tail"]].to_string())
    for x in ("noise_rho","noise_kappa","noise_tau"):
        if x in p: print("  ",x,np.quantile(p[x],[.05,.5,.95]).round(3))
