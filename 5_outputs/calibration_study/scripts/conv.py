import sys,xarray as xr,arviz as az,numpy as np
D="5_outputs/data20261215/mirt_lineageprior_lineagebm"
b=xr.open_dataset(f"{D}_k1/trace_mirt_k1_lineageprior_lineagebm.nc",group="posterior")
for t in sys.argv[1:]:
    f=f"{D}{t}_k1/trace_mirt_k1_lineageprior_lineagebm{t}.nc"; p=xr.open_dataset(f,group="posterior"); s=xr.open_dataset(f,group="sample_stats"); v=[x for x in ("noise_rho","sigma_b","theta","D","A","lin_spread","lin_offset_sd") if x in p]; r=az.rhat(p[v]); e=az.ess(p[v])
    print(">",t,"div",int(s.diverging.sum()),{x:(round(float(r[x].max()),3),int(e[x].min())) for x in v})
    if "noise_rho" in p:
        q=p.noise_rho.values; rho=float(q.mean()); print(">  rho",round(rho,3),np.quantile(q,[.05,.95]).round(3),"per chain",q.mean(1).round(3)); own=(p.sigma_b*np.sqrt(1-p.noise_rho)).mean(("chain","draw")).values; print(">  median own noise",np.median(own).round(4))
    s0,s1=b.sigma_b.mean(("chain","draw")).values,p.sigma_b.mean(("chain","draw")).values; print(">  median sigma_b base",np.median(s0).round(4),"now",np.median(s1).round(4),"corr of log",np.corrcoef(np.log(s0),np.log(s1))[0,1].round(3)); a,c=b.theta.mean(("chain","draw")).values.ravel(),p.theta.mean(("chain","draw")).values.ravel(); print(">  abilities corr",np.corrcoef(a,c)[0,1].round(4),"sd ratio",(c.std()/a.std()).round(3))
