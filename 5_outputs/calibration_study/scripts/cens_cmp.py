import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, xarray as xr
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; D="5_outputs/data20261215/mirt_lineageprior_lineagebm"
z=np.load(S+"ex_base_0.npz"); q=np.load(S+"fx_base_0_0.npz") if __import__("os").path.exists(S+"fx_base_0_0.npz") else np.load(__import__("glob").glob(S+"*floorcens*.npz")[0]) if __import__("glob").glob(S+"*floorcens*.npz") else None
A=xr.open_dataset(D+"_k1/trace_mirt_k1_lineageprior_lineagebm.nc",group="posterior"); B=xr.open_dataset(D+"_floorcens_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens.nc",group="posterior")
sa,sb=[np.log(x["sigma_b"]) for x in (A,B)]; r=np.exp(sb.mean(("chain","draw"))-sa.mean(("chain","draw"))).to_series(); sd=((sb.mean(("chain","draw"))-sa.mean(("chain","draw")))/sa.std(("chain","draw"))).to_series()
bench=z["benchmark"]; mod=z["model"]; keep=z["keep"]
print("> benches with largest sigma change"); o=r.sort_values(ascending=False)
sA=np.exp(sa.mean(("chain","draw"))).to_series()
if q is not None:
    ra=q["raised"].astype(bool) if q["raised"].dtype==bool or len(q["raised"])==len(bench) else np.isin(np.arange(len(bench)),q["raised"])
    print("> raised",ra.sum(),"of which kept in PIT",(ra&keep).sum(),"excluded rows",(~keep).sum())
    n=pd.Series(bench).value_counts(); nr=pd.Series(bench[ra]).value_counts()
    t=pd.DataFrame(dict(n=n,raised=nr)).dropna().join(pd.DataFrame(dict(sig=sA.round(4),ratio=r.round(3),z=sd.round(2)))); print(t.sort_values("raised",ascending=False).to_string())
    oth=r.drop(t.index); print("> other benches ratio min/median/max",oth.min().round(3),oth.median().round(3),oth.max().round(3))
    th=[x["theta"].mean(("chain","draw")).values.squeeze() for x in (A,B)]; sdt=A["theta"].std(("chain","draw")).values.squeeze(); nm=A[A["theta"].dims[2]].values
    dt=pd.Series((th[1]-th[0]),index=nm); m=np.unique(mod[ra]); dz=pd.Series((th[1]-th[0])/sdt,index=nm)
    print("> theta sd",th[0].std().round(3)); print("> models with a raised score",len(m),"mean shift",dt.reindex(m).mean().round(4),"max |shift| in post sd",dz.abs().max().round(2),"others max",dz.drop(m,errors="ignore").abs().max().round(2)); print(pd.DataFrame(dict(d=dt,z=dz)).reindex(m).sort_values("z").round(3).head(6))
print(o.head(8).round(3).to_dict(),o.tail(5).round(3).to_dict())
