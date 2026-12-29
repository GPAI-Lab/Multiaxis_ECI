"""Left-out PIT -> normal residuals z of the K=1 fit with censoring, gamma and rho, one row per score, with covariates."""
import sys,os,warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, arviz as az
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"
def rd(k,CH):
    z=[]
    for c in CH:
        q=[np.load(f"{S}/fx_{k}_{c}_{o}.npz") for o in range(4)]; z.append((np.concatenate([a["LD"] for a in q]).astype(float),np.concatenate([a["below"] for a in q]),q[0],np.concatenate([a["mu"] for a in q]) if "mu" in q[0] else None))
    ld=np.concatenate([a[0] for a in z]); b=np.concatenate([a[1] for a in z]); lw,kk=az.psislw(-ld.T); w=np.exp(np.asarray(lw)).T; p=(w*b).sum(0); q=z[0][2]; r=q["raised"].astype(bool); p=np.where(r,p*q["usc"],p)
    d=pd.DataFrame(dict(model=q["model"],benchmark=q["benchmark"],pit=p,keep=q["keep"],raised=r,k=np.asarray(kk)))
    if z[0][3] is not None:
        mu=np.concatenate([a[3] for a in z]); d["mu"]=(w*mu).sum(0); d["y"]=q["y"]; d["N"]=q["n_items"]; d["c"]=q["c"]
    return d
d=rd("floorcens_gammashare",[1,4])
for n,k in (("base_g","floorcens_gamma"),("cens","floorcens")): d["pit_"+n]=rd(k,[1,4])["pit"]
B="5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/"
L=pd.read_csv(B+"lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string"); print("lineage cols",list(L.columns)); d["rel"]=d.model.map(L["node"]).fillna(d.model); d["chain_"]=d.model.map(L["chain"]) if "chain" in L else np.nan
g=d.groupby(["rel","benchmark"]).model; d["size"]=g.transform("size"); eps=1/1600; d["z"]=norm.ppf(d.pit.clip(eps,1-eps)); d.to_pickle(S+"/resid.pkl"); e=d[d.keep]; u=e.pit
print("n",len(e),"mean",u.mean().round(4),"var",u.var().round(4),"z mean",e.z.mean().round(3),"z sd",e.z.std().round(3),"robust sd (IQR)",((e.z.quantile(.75)-e.z.quantile(.25))/1.349).round(3),"kurt",e.z.kurt().round(2),"skew",e.z.skew().round(3))
print("coverage central 20/50/80/90/95/98:",[round(float(((u-.5).abs()<a/2).mean()),3) for a in (.2,.5,.8,.9,.95,.98)]); print("hist deciles",np.histogram(u,10,(0,1))[0]/len(u)*10)
h=np.histogram(u,20,(0,1))[0]/len(u)*20; print("first/last 5% bins",h[0].round(2),h[-1].round(2))
