"""r-hat of the abilities axis by axis, each axis identified by its loadings in mirt_loadings.csv (the display frame). conv_axes.py [CHAINS_LEFT_OUT...]"""
import sys,types,itertools,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import numpy as np, pandas as pd, xarray as xr, arviz as az
from multiaxis_eci.analysis.factors import mirt_factors_from_trace
D="5_outputs/data20261215/mirt_lineageprior_lineagebm/"
p=xr.open_dataset(D+"trace_mirt_k4_lineageprior_lineagebm.nc",group="posterior").isel(draw=slice(None,None,2))
L=pd.read_csv(D+"mirt_loadings.csv").pivot(index="benchmark",columns="axis",values="loading_median").loc[[str(b) for b in p.bench.values]].values
A,t,_=mirt_factors_from_trace(types.SimpleNamespace(posterior=p)); m=np.median(A[::3],0); C=np.corrcoef(L.T,m.T)[:4,4:]; q=max(itertools.permutations(range(4)),key=lambda q:sum(C[i,q[i]] for i in range(4)))
print("display axis -> column",[int(x)+1 for x in q],"corr",[C[i,q[i]].round(3) for i in range(4)]); t=t[:,:,list(q)].reshape(50,-1,t.shape[1],4)
for out in([24],[]):
    k=[c for c in range(50) if c not in out]; ds=az.convert_to_dataset({"t":t[k]}); r=np.asarray(az.rhat(ds)["t"]); s=np.asarray(az.ess(ds)["t"])
    print("without",out,"| share above 1.1 on axes 1-4",(100*(r>1.1).mean(0)).round(1),"max per axis",r.max(0).round(2),"min ESS",s.min(0).round(0),flush=True)
