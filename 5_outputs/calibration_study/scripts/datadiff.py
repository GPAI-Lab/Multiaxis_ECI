"""What changed in the fitted data between the 2 Dec flagship and the 15 Dec fit."""
import pandas as pd
R=__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/Multiaxis_ECI/5_outputs/"
n=pd.read_csv(R+"data20261215/mirt_lineageprior_lineagebm/mirt_residuals.csv"); o=pd.read_csv(R+"data20261202/mirt_lineageprior_lineagebm/mirt_residuals.csv")
bn,bo=set(n.benchmark),set(o.benchmark); print("scores",len(o),"->",len(n)); print("benchmarks removed",{b:int((o.benchmark==b).sum()) for b in bo-bn}); print("benchmarks added",{b:int((n.benchmark==b).sum()) for b in bn-bo})
m=o.merge(n,on=["model","benchmark"],how="outer",suffixes=("_o","_n"),indicator=True); c=m[m.benchmark.isin(bn&bo)]
print("on common benchmarks:",c._merge.value_counts().to_dict(),"| changed by > 0.001:",int(((c.score_o-c.score_n).abs()>.001).sum()))
print("models removed",len(set(o.model)-set(n.model)),"added",len(set(n.model)-set(o.model)))
print("new scores by benchmark",c[c._merge=="right_only"].benchmark.value_counts().head(14).to_dict()); print("dropped scores by benchmark",c[c._merge=="left_only"].benchmark.value_counts().head(10).to_dict())
print("changed by benchmark",c[(c.score_o-c.score_n).abs()>.001].benchmark.value_counts().head(8).to_dict())
