"""Independent check in the numpy likelihood (integrated_loo.py): how jagged is chain 24's likelihood in ARC-AGI's difficulty,
with the edge guard at its present value and at 4e-2, and what does the larger guard change on a healthy chain?"""
import sys; sys.path.insert(0,"2_model")
import io,contextlib,numpy as np, xarray as xr
from pathlib import Path
from multiaxis_eci.scripts import load
import multiaxis_eci.models.mirt as M
il=load("4_diagnostics/integrated_loo.py"); T=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
b=ctx["data"].blookup.sort_values("benchmark_idx")["benchmark"].tolist().index("ARC-AGI")
def ll(f,h=0.):
    g=dict(f); g["D"]=f["D"].copy().astype(float); g["D"][:,b]+=h; return il.conditional_loglik(g).sum(1)
with xr.open_dataset(T,group="posterior") as p: F={c:il.fit_arrays(p,[c],ctx,4) for c in (24,23,31,7)}
for v in (4e-4,4e-3,4e-2):
    M.NOISE_MIN_4V=v
    print("guard",v,"chain 24, change of log-likelihood when D moves by 1e-5, 1e-3:",(ll(F[24],1e-5)-ll(F[24])).round(3),(ll(F[24],1e-3)-ll(F[24])).round(1),"| healthy 23:",(ll(F[23],1e-5)-ll(F[23])).round(5))
M.NOISE_MIN_4V=4e-4; base={c:ll(F[c]) for c in F}; M.NOISE_MIN_4V=4e-2
print("4e-2 against 4e-4 on healthy chains:",{c:(ll(F[c])-base[c]).round(2).tolist() for c in (23,31,7)})
