"""Rewrite mirt_gof_k4.json and mirt_residuals.csv on the chains the deliverables read (the fit wrote them on every chain, frozen one included). selected_gof.py TRACE [THIN]"""
import sys,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
from pathlib import Path
import pandas as pd, xarray as xr, arviz as az
from multiaxis_eci import integrated_pit
from multiaxis_eci.analysis import FitSpec, best_mode_chains
from multiaxis_eci.ppc import compute_gof, pointwise_log_lik, posterior_predictive_mirt
from multiaxis_eci.scripts import load
T=Path(sys.argv[1]); thin=int(sys.argv[2]) if len(sys.argv)>2 else 1; P=load("4_diagnostics/3_plot_mirt.py"); ch=best_mode_chains(T)
spec=P._spec_of(T); idata=spec.open_posterior(keep=P.PLOT_VARS,thin=thin,path=T,log_lik=True,chains=ch)
data,floor_c,n_eff=spec.load_data(idata); n=spec.binomial_n(data); kw=dict(floor_c=floor_c,n_eff=n_eff,binomial_n=n)
yrep=posterior_predictive_mirt(idata,data,**kw); mu=posterior_predictive_mirt(idata,data,return_mean=True,**kw)
g=compute_gof(yrep,data,mu,pointwise_log_lik(idata),integrated=integrated_pit.for_idata(T,idata,data))
assert g.metrics["pit_kind"]!="in-sample",g.metrics["pit_kind"]
b=data.blookup.sort_values("benchmark_idx")["benchmark"].tolist(); m=data.mlookup.sort_values("model_idx")["model"].tolist()
save=load("3_fit/fit.py"); save.save_json(g.metrics,T.parent/"mirt_gof_k4.json")
save.save_df(pd.DataFrame({"model":[m[i] for i in data.model_idx],"benchmark":[b[i] for i in data.bench_idx],"score":data.scores,"pred_mean":g.y_pred_mean,"residual":data.scores-g.y_pred_mean}),T.parent/"mirt_residuals.csv")
print(len(ch),"chains, thin",thin,yrep.shape,g.metrics)
