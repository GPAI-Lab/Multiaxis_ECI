"""One row per score of the flagship fit, with its left-out predictive probability (49 sound chains)."""
import sys,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
from pathlib import Path
import numpy as np, pandas as pd, arviz as az
from multiaxis_eci import integrated_pit
from multiaxis_eci.analysis import best_mode_chains
from multiaxis_eci.scripts import load
from multiaxis_eci.ppc import loo_weights
D=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm"); T=D/"trace_mirt_k4_lineageprior_lineagebm.nc"; ch=best_mode_chains(T)
P=load("4_diagnostics/3_plot_mirt.py"); spec=P._spec_of(T); idata=spec.open_posterior(keep=["D"],thin=50,path=T,chains=ch)
data,floor_c,_=spec.load_data(idata); g=integrated_pit.load(T,data,list(ch)); n=spec.binomial_n(data)
w,k=loo_weights(g.log_dens); pit=np.clip((w*g.below).sum(0),0,1); lpd=np.log((w*np.exp(g.log_dens)).sum(0))
b=data.blookup.sort_values("benchmark_idx")["benchmark"].tolist(); m=data.mlookup.sort_values("model_idx")["model"].tolist()
r=pd.DataFrame(dict(model=[m[i] for i in data.model_idx],benchmark=[b[i] for i in data.bench_idx],score=data.scores,left_out_pit=pit,left_out_log_density=lpd,pareto_k=k,raised_to_chance=data.raised if data.raised is not None else False))
q=pd.read_csv(D/"mirt_residuals.csv"); assert (q.model==r.model).all() and (q.benchmark==r.benchmark).all()
r["fitted_mean"]=q.pred_mean; r["residual"]=q.residual; r["n_items"]=(np.asarray(n,float)[data.bench_idx] if len(n)==data.n_benchmarks else np.asarray(n,float)); r["n_scores_of_model"]=r.groupby("model").score.transform("size"); r["n_scores_of_benchmark"]=r.groupby("benchmark").score.transform("size")
r["tail"]=np.minimum(pit,1-pit); s=pd.read_csv("0_input/all_scores_flat.csv").rename(columns={"model_version":"model"})
s=s[["model","benchmark","release_date","organization","source","source_url","feed","category","reasoning_level","lower_bound","ceiling"]]; print("dup",s.duplicated(["model","benchmark"]).sum())
r=r.merge(s.drop_duplicates(["model","benchmark"]),on=["model","benchmark"],how="left").sort_values(["tail","left_out_log_density"]); r.to_csv(Path(sys.argv[1]),index=False)
print(len(r),"tail<.001",(r["tail"]<.001).sum(),"<.005",(r["tail"]<.005).sum(),"<.01",(r["tail"]<.01).sum(),"no source",r.source.isna().sum()); print(r.head(25)[["model","benchmark","score","fitted_mean","left_out_pit","left_out_log_density","feed"]].to_string())
