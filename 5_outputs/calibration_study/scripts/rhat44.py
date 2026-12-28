import json,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, arviz as az
N="5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"; O="5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
D={m["label"]:m["chains"] for m in json.load(open(O.replace("trace_mirt","mirt_modes_trace_mirt").replace(".nc",".json")))["modes"]}
for k,f,ch in (("new, 10 chains",N,list(range(10))),("2 Dec, 10 first chains of D",O,D["D"][:10]),("2 Dec, 10 first chains of E",O,D["E"][:10]),("2 Dec, seed 44, all solutions",O,list(range(10)))):
    with xr.open_dataset(f,group="posterior") as p:
        q=p[["A","theta","D"]].isel(chain=ch); A=q["A"].transpose("chain","draw","bench","latent").values; T=q["theta"].transpose("chain","draw","model","latent").values; Dd=q["D"].transpose("chain","draw","bench").values
    g=np.random.default_rng(0); m=g.integers(0,T.shape[2],400); b=g.integers(0,A.shape[2],400)
    e=np.einsum("cdnk,cdnk->cdn",T[:,:,m],A[:,:,b])-Dd[:,:,b]; ds=az.convert_to_dataset({"e":e})
    r=np.asarray(az.rhat(ds)["e"]); s=np.asarray(az.ess(ds)["e"])
    print(k,"| expected score (logit), rhat median/95%/max",np.quantile(r,[.5,.95,1]).round(3),"ess min/median",int(s.min()),int(np.median(s)),flush=True)
