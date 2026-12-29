"""Carry posterior draws of the 2 Dec flagship (solutions D and A) over to the variables of the 15 Dec model: --init-from file."""
import pickle, sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
O=__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
N=S+"t1215/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
o,n=(pickle.load(open(S+f,"rb")) for f in ("old.pkl","new.pkl")); assert o["levels"]==n["levels"]
new=xr.open_dataset(N,group="posterior"); old=xr.open_dataset(O,group="posterior")
STARTS=[("D",4),("D",13),("A",1),("A",28)]
bmap={b:o["bench"].index({"CritPt v2":"CritPt"}.get(b,b)) if {"CritPt v2":"CritPt"}.get(b,b) in o["bench"] else None for b in n["bench"]}
print("benchmarks without an old value",[b for b,i in bmap.items() if i is None])
nm={m:i for i,m in enumerate(o["models"])}; onode={m:k for k,g in enumerate(o["nodes"]) for m in g}; ogrp={m:k for k,g in enumerate(o["groups"]) for m in g}
gap_top=new["ceiling_gap_raw"].max(("chain","draw")).values                       # stays under the new data's upper bound
par=np.full(len(n["nodes"]),-1); L=n["lin"]; d_in={v:k for k,v in n["child"].items()}
paths=[set(np.flatnonzero(L["C"][k])) for k in range(len(n["nodes"]))]; chain=L["B"].argmax(1)
for k in range(len(par)):
    if k in d_in:
        q=[j for j in range(len(par)) if chain[j]==chain[k] and paths[j]==paths[k]-{d_in[k]}]; par[k]=q[0]
order=sorted(range(len(par)),key=lambda k:len(paths[k])); out={v:[] for v in new.data_vars}; miss={}
for mode,c in STARTS:
    p={v:old[v].isel(chain=c,draw=-1).values.astype(float) for v in old.data_vars}; q={}
    for v in new.data_vars:
        if v in p and p[v].shape==new[v].shape[2:] and v not in("lin_delta_z",): q[v]=p[v].copy()      # scales, effort means, taus
    for v in ("A","A_z","D","D_z","ceiling_d","ceiling_gap","ceiling_gap_raw","phi_b","sigma_b","sigma_b_z"):
        q[v]=np.stack([p[v][i] if i is not None else np.median(p[v],0) for i in bmap.values()])
    q["ceiling_gap_raw"]=np.minimum(q["ceiling_gap_raw"],.95*gap_top)
    psi_o=o["lin"]["B"]@p["lin_base"]+o["lin"]["C"]@(p["lin_drift"]*o["dt"][:,None]+p["lin_spread"]*np.sqrt(o["dt"])[:,None]*p["lin_delta_z"])
    psi=np.full((len(par),4),np.nan); dz=np.zeros((len(n["dt"]),4)); m_node=0
    for k in order:
        src=[onode[m] for m in n["nodes"][k] if m in onode]
        step=None if par[k]<0 else p["lin_drift"]*n["dt"][d_in[k]]
        if src: psi[k]=psi_o[src[0]]
        else:
            free=[nm[m] for m in n["nodes"][k] if m in nm]; m_node+=1
            psi[k]=p["theta"][free[0]] if free else (0 if par[k]<0 else psi[par[k]]+step)
        if par[k]>=0: dz[d_in[k]]=(psi[k]-psi[par[k]]-step)/(p["lin_spread"]*np.sqrt(n["dt"][d_in[k]]))
    base=np.stack([psi[next(k for k in range(len(par)) if chain[k]==j and par[k]<0)] for j in range(len(n["chains"]))])
    q["lin_delta_z"]=np.clip(dz,-4,4); q["lin_base"]=base
    q["lin_offset_z"]=np.stack([p["lin_offset_z"][next((ogrp[m] for m in g if m in ogrp),0)] if any(m in ogrp for m in g) else np.zeros(4) for g in n["groups"]])
    fr=[n["models"][i] for i in n["free"]]; q["theta_skew"]=np.concatenate([np.stack([p["theta"][nm[m]] if m in nm else np.zeros(4) for m in fr]),base])
    q.update(noise_rho=np.float64(.8),noise_kappa=np.float64(.84),noise_tau=np.float64(.59))
    psi2=L["B"]@base+L["C"]@(p["lin_drift"]*n["dt"][:,None]+p["lin_spread"]*np.sqrt(n["dt"])[:,None]*q["lin_delta_z"])
    miss[mode,c]=(m_node,sum(not any(m in ogrp for m in g) for g in n["groups"]),sum(m not in nm for m in fr),float(np.abs(dz).max()),float(np.abs(psi2-psi).max()))
    q["theta"]=np.full(new["theta"].shape[2:],np.nan)
    for v in out: out[v].append(np.asarray(q[v],dtype=float).reshape(new[v].shape[2:]))
print("per start: new nodes, new variant groups, new lone models, largest step (sd), gap in node level",miss)
ds=xr.Dataset({v:(("chain","draw",*new[v].dims[2:]),np.stack(a)[:,None]) for v,a in out.items()},attrs={"starts":str(STARTS)})
ds.to_netcdf(S+"starts_DA.nc",group="posterior",mode="w"); print("written",dict(ds.sizes)["chain"],"starts")
