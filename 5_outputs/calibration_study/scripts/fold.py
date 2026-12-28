import sys,warnings; warnings.filterwarnings("ignore"); sys.argv=["x"]
from pathlib import Path
import numpy as np, xarray as xr
from scipy.special import expit
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.models import mirt
tr=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_arcshare_k1/trace_mirt_k1_lineageprior_lineagebm_arcshare.nc")
for ch in range(6):
    f=il.load_fit(tr,[ch]); d=f["data"]; b=d.bench_idx; ix=np.arange(0,f["S"],10)
    p=xr.open_dataset(tr,group="posterior").isel(chain=ch); u,_=mirt.affinity_units(d,f["lin"])
    e=np.einsum("sjk,sjk->sj",f["A"][ix][:,b],f["theta"][ix][:,d.model_idx])-f["D"][ix][:,b]
    m=np.clip(f["c"][None]+(f["ceil"][ix][:,b]-f["c"][None])*expit(e),1e-9,1-1e-9); a=np.arcsin(np.sqrt(m))
    s=np.sqrt(p["noise_rho"].values[ix])[:,None]*p["sigma_b"].values[ix][:,b]*p["affinity_z"].values[ix][:,u]; t=a+s
    fo=(t<0)|(t>np.pi/2); r=fo.mean(0)
    print(">",ch,"folded share %.4f"%fo.mean(),"scores folded >50%% of draws: %d"%(r>.5).sum(),">10%%: %d"%(r>.1).sum(),"fold depth >0.05 rad share %.4f"%((t<-.05)|(t>np.pi/2+.05)).mean())
