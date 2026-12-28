"""Where the remaining gap sits in the new K=4 fit: 50% cover and tails by type of score."""
import sys,io,contextlib,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, xarray as xr
from pathlib import Path
from scipy.stats import norm
sys.path.insert(0,"2_model")
from multiaxis_eci.scripts import load
from multiaxis_eci import integrated_pit as ip, ppc
from multiaxis_eci.models import mirt
T=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
il=load("4_diagnostics/integrated_loo.py")
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
d=ctx["data"]; I=ip.load(T,d); w,k=ppc.loo_weights(I.log_dens); p=np.clip((w*I.below).sum(0),0,1)
names=d.mlookup.sort_values("model_idx")["model"].to_numpy(); bench=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
m=pd.Series(names[d.model_idx]); suf=m.str.extract(r"_(none|chat|minimal|low|medium|high|xhigh|max)$")[0]
rel=m.str.replace(r"_(none|chat|minimal|low|medium|high|xhigh|max)$","",regex=True)
g=pd.DataFrame({"rel":rel,"b":bench[d.bench_idx],"lev":suf.map(dict(none=-1,chat=-1,minimal=0,low=1,medium=2,high=3,xhigh=4,max=5)),"p":p,"y":d.scores})
G=g.groupby(["rel","b"]); g["n"]=G["p"].transform("size"); g["lo"]=G["lev"].transform("min"); g["hi"]=G["lev"].transform("max")
mid=(g.n>=3)&(g.lev>g.lo)&(g.lev<g.hi)
def r(l,s):
    q=g.p[s]; print(f"{l:34s} n {s.sum():5d} var {q.var():.4f} cov50 {((q>.25)&(q<.75)).mean()*100:.1f} cov90 {((q>.05)&(q<.95)).mean()*100:.1f} low1% {(q<.01).mean()*100:.1f} high1% {(q>.99).mean()*100:.1f}")
r("all",g.p>-1); r("alone on its benchmark",g.n==1); r("group of 2",g.n==2); r("group >=3, end levels",(g.n>=3)&~mid); r("group >=3, middle levels",mid)
r("score < 5%",g.y<.05); r("5-95%",(g.y>=.05)&(g.y<=.95)); r("> 95%",g.y>.95)
r("human tiers",pd.Series(~I.integrated))
lo=g[(g.p<.002)].sort_values("p").head(18); print(lo[["rel","b","y","p"]].to_string())
c=g[g.p<.01].b.value_counts().head(8); print("benchmarks of the scores below 1%:",dict(c)); print("releases:",dict(g[g.p<.01].rel.value_counts().head(8)))
