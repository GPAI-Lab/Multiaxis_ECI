"""Which benchmarks define each axis (largest axis_share on it), and how firmly: share of the 49 chains where that axis is also the benchmark's first. axis_sets.py TRACE"""
import sys,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
T=Path(sys.argv[1]); a=pd.read_csv(T.parent/"mirt_loadings.csv"); sh=a.pivot(index="benchmark",columns="axis",values="axis_share"); ld=a.pivot(index="benchmark",columns="axis",values="loading_median")
with xr.open_dataset(T,group="posterior") as p:
    b=[str(x) for x in p["bench"].values]; A=p["A"].isel(draw=slice(0,None,20)).transpose("chain","draw","bench","latent").values
ref=ld.loc[b].values; ch=[c for c in range(50) if c!=24]; W=[]
for c in ch:
    m=A[c].mean(0); u,v=linear_sum_assignment(-np.corrcoef(ref.T,m.T)[:4,4:]); q=np.median(A[c][:,:,v],0); W.append(q.argmax(1))
W=np.array(W); s=sh.loc[b].values; top=s.argmax(1)
for k in range(4):
    i=[j for j in np.argsort(-s[:,k]) if top[j]==k]
    print(f"\naxis{k+1}: {len(i)} benchmarks whose first axis it is (share, loading, share of chains that agree)"); print("  "+"; ".join(f"{b[j]} {s[j,k]:.2f} {ref[j,k]:.1f} {(W[:,j]==k).mean():.0%}" for j in i))
