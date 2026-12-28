"""Names of every row of the lineage and ability variables of one fit, from its own data and lineage map."""
import sys,io,contextlib,pickle,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
from pathlib import Path
sys.path.insert(0,"2_model")
from multiaxis_eci.scripts import load
T=Path(sys.argv[1]); il=load("4_diagnostics/integrated_loo.py")
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
d,lin=ctx["data"],ctx["lin"]; mn=d.mlookup.sort_values("model_idx")["model"].astype(str).tolist(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].astype(str).tolist()
row=np.asarray(lin.row_idx); node=np.asarray(lin.node_idx); grp=np.asarray(lin.offset_group)
nodes=[sorted(mn[r] for r in row[node==k]) for k in range(lin.n_nodes)]
groups=[sorted(mn[r] for r in row[grp==k]) for k in range(lin.n_groups)]
parent,din,_=il.lineage_graph(lin); child={int(j):n for n,j in enumerate(din) if j>=0}
free=np.setdiff1d(np.arange(len(mn)),row)
print("models",len(mn),"chained",len(row),"free",len(free),"chains",lin.n_chains,"nodes",lin.n_nodes,"deltas",lin.n_deltas,"groups",lin.n_groups,"free+chains",len(free)+lin.n_chains,"human rows",len(ctx["human_rows"]),"levels",lin.effort_levels)
print("empty nodes",sum(not x for x in nodes),"parents missing",sum(j not in child for j in range(lin.n_deltas)))
with xr.open_dataset(T,group="posterior") as p:   # rows of theta_skew against theta, on one draw
    s=p.isel(chain=0,draw=0); th=s["theta"].values; sk=s["theta_skew"].values; n=len(free)
    print("theta of free models = first theta_skew rows:",np.abs(th[free]-sk[:n]).max() if sk.shape[0]>=n else None)
    lb=s["lin_base"].values; print("lin_base = last theta_skew rows:",np.abs(lb-sk[-len(lb):]).max())
pickle.dump(dict(models=mn,bench=bn,free=free,nodes=nodes,groups=groups,child=child,chains=list(lin.chain_names),levels=lin.effort_levels,dt=np.asarray(lin.delta_dt),lin=dict(B=lin.B,C=lin.C,row=row,node=node,grp=grp)),open(sys.argv[2],"wb"))
