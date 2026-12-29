import sys,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import pandas as pd, json, numpy as np
from multiaxis_eci.analysis import FLAGSHIP_TRACE, FitSpec, best_mode_chains
from multiaxis_eci.analysis import human_placement as H
import inspect
D=FLAGSHIP_TRACE.parent; a=pd.read_csv(D/"mirt_loadings.csv"); ld=a.pivot(index="benchmark",columns="axis",values="loading_median")
import xarray as xr, arviz as az
from types import SimpleNamespace
spec=FitSpec.from_trace(SimpleNamespace(posterior=xr.open_dataset(FLAGSHIP_TRACE,group="posterior")),FLAGSHIP_TRACE)
hs=H.human_scores(spec); names=json.load(open(D/"axis_names.json"))["axes"]; rules,forced=H.content_rules(),H.forced_pairs()
allr=pd.read_csv(H.CONTENT_FILE,keep_default_na=False); A=ld.values; bench=list(ld.index); sh=(A**2/(A**2).sum(1,keepdims=True)); hs.to_csv("/private/tmp/claude-502/s/636559343959/scratchpad/calib/hs.csv",index=False)
for k in range(4):
    t=names[f"axis{k+1}"]["title"]; j=rules.get(t,{}); r=H.axis_benchmarks(k,A,bench,j,forced.get(t,set()),set(hs.benchmark)); own=set(hs.benchmark)
    print(f"\n### axis{k+1} {t}\n used+human:",[b for b in r["used"] if b in own]); print(" forced:",forced.get(t))
    for w in ("unjudged","unjudged_secondary"):
        print(" "+w)
        for b in r[w]:
            q=hs[hs.benchmark==b]; prev=allr[(allr.benchmark==b)&(allr.tier=="")]
            print(f"   {b} share {sh[bench.index(b),k]:.2f} | "+", ".join(f"{x.tier} {x.score:.2f}" for x in q.itertuples())+" | "+"; ".join(f"{x.axis_title}={x.keep}" for x in prev.itertuples()))
