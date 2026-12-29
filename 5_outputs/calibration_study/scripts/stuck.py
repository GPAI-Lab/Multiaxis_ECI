"""What is wrong with one chain: parameters far from the other chains, benchmarks that lose likelihood, sampler state."""
import sys,json,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
T,c0=sys.argv[1],int(sys.argv[2])
with xr.open_dataset(T,group="posterior") as p:
    ok=[c for c in range(p.sizes["chain"]) if c!=c0]; print(dict(p.sizes))
    for v in p.data_vars:
        if v in ("A","theta") or p[v].dtype.kind!="f" or p[v].dims[:2]!=("chain","draw"): continue
        x=p[v].isel(draw=slice(0,None,20)).values; m=x.mean(1); o=m[ok]; s=x[ok].std((0,1))+1e-9; g=np.abs(m[c0]-o.mean(0))/s
        if np.max(g)>4:
            f=np.ravel(g); top=f.argsort()[::-1][:4]; dims=p[v].dims[2:]
            lab=[ "/".join(str(p[d].values[i])[:28] if d in p.coords else str(i) for d,i in zip(dims,np.unravel_index(t,g.shape))) for t in top] if dims else [""]
            print(f"{v:26s} n>4sd {(f>4).sum():4d}/{f.size}",[(l,round(float(np.ravel(m[c0])[t]),2),"others",round(float(np.ravel(o.mean(0))[t]),2)) for l,t in zip(lab,top)])
    A=p["A"].isel(draw=slice(0,None,20)).transpose("chain","draw","bench","latent").values; bn=[str(b) for b in p["bench"].values]
    print("A chain mean by axis: sum",A[c0].mean(0).sum(0).round(1),"others",np.median(A[ok].mean(1).sum(1),0).round(1),"max",A[c0].mean(0).max(0).round(1))
    print("axis corr of abilities in the chain"); th=p["theta"].isel(chain=c0,draw=slice(0,None,40)).transpose("draw","model","latent").values; print(np.corrcoef(th.mean(0).T).round(2)); print("theta sd by axis",th.mean(0).std(0).round(2),"max |theta|",np.abs(th).max().round(1))
with xr.open_dataset(T,group="log_likelihood") as l:
    x=l["obs"].isel(draw=slice(0,None,20)).values.astype(float); d=x[c0].mean(0)-x[ok].mean((0,1))
sys.path.insert(0,"2_model"); 
import pandas as pd
r=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm/mirt_residuals.csv"); assert len(r)==len(d)
r["d"]=d; g=r.groupby("benchmark").d.agg(["sum","count"]).sort_values("sum"); print(g.head(8).round(0).to_string()); print("gains:",g["sum"].tail(3).round(0).to_dict(),"total",round(d.sum())); print("worst scores"); print(r.nsmallest(8,"d")[["model","benchmark","score","pred_mean","d"]].round(2).to_string(index=False))
g=r.groupby("model").d.agg(["sum","count"]).sort_values("sum"); print("models",g.head(6).round(0).to_string())
with xr.open_dataset(T,group="sample_stats") as s:
    for v in ("step_size","n_steps","tree_depth","depth","energy","logp","diverging","mean_tree_accept","step_size_bar"):
        if v in s: y=s[v].values.astype(float); print(f"{v:18s} chain {y[c0].mean():.4g}  others median {np.median(y[ok].mean(1)):.4g}")
