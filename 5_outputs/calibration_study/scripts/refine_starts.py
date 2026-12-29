"""The starts carried over from solutions D and A: set what did not exist on 2 Dec (2 benchmarks, new models, nodes and
variants) by penalised least squares on the scores, with the old loadings, abilities and scales held fixed."""
import os,sys,io,contextlib,warnings,pickle; warnings.filterwarnings("ignore")
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"),"2"))
sys.path.insert(0,"2_model")
import numpy as np, xarray as xr
from pathlib import Path
from scipy.optimize import least_squares
from multiaxis_eci.scripts import load
il=load("4_diagnostics/integrated_loo.py"); S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
T=Path(S+"t1215/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
d,lin=ctx["data"],ctx["lin"]; o,n=(pickle.load(open(S+f,"rb")) for f in ("old.pkl","new.pkl")); Bi=np.asarray(d.bench_idx); Mi=np.asarray(d.model_idx); y=np.clip(d.scores,0,1).astype(float)
ds=xr.open_dataset(S+"starts_DA.nc",group="posterior").load(); f0=il.fit_arrays(ds,[0],ctx,1); c=np.asarray(f0["c"]); N=np.asarray(f0["n_items"]); chk=np.load(S+"th_check.npz")
Bm,Cm=np.asarray(lin.B),np.asarray(lin.C); dt=np.asarray(lin.delta_dt); row,node,grp=map(np.asarray,(lin.row_idx,lin.node_idx,lin.offset_group)); free=n["free"]; old=set(o["models"])
sig=lambda x:1/(1+np.exp(-x)); par=np.full(len(Bm),-1); dn={v:k for k,v in n["child"].items()}; path=[frozenset(np.flatnonzero(r)) for r in Cm]; ch=Bm.argmax(1); where={(ch[k],path[k]):k for k in range(len(Bm))}
for k,j in dn.items(): par[k]=where[ch[k],path[k]-{j}]
newnode=[k for k in range(len(Bm)) if not any(m in old for m in n["nodes"][k])]; newgrp=[g for g in range(len(n["groups"])) if not any(m in old for m in n["groups"][g])]; lone=[i for i,r in enumerate(free) if n["models"][r] not in old]
newb=[b for b in range(len(n["bench"])) if n["bench"][b] not in o["bench"]]
print("free to move: benchmarks",[n["bench"][b] for b in newb],"nodes",len(newnode),"variant groups",len(newgrp),"lone models",len(lone))
for s in range(ds.sizes["chain"]):
    q={v:ds[v].values[s,0] for v in ds.data_vars}                    # views: edits go to ds
    lv=np.r_[q["effort_m"],0.][np.asarray(lin.offset_level)]+float(q["effort_token_slope"])*np.asarray(lin.offset_log2_tokens)
    means=lv[:,None]*q["effort_dir"]+(np.asarray(lin.offset_base,float)[:,None]*q["variant_base_mu"] if lin.offset_base is not None else 0)
    osd=float(q["lin_offset_sd"]); sp=q["lin_spread"]; dr=q["lin_drift"]
    psi=Bm@q["lin_base"]+Cm@(dr*dt[:,None]+sp*np.sqrt(dt)[:,None]*q["lin_delta_z"])
    def theta():
        t=np.empty((len(n["models"]),4)); t[free]=q["theta_skew"][:len(free)]; t[row]=psi[node]+(means+osd*q["lin_offset_z"])[grp]; return t
    if f"th{s}" in chk: print("start",s,"abilities rebuilt vs PyMC's own, largest gap",np.abs(theta()-chk[f"th{s}"]).max().round(6))
    def res(th,r,A=None,D=None):                                     # standardised residuals of the scores r
        b=Bi[r]; e=(th*(q["A"][b] if A is None else A)).sum(-1)-(q["D"][b] if D is None else D); m=np.clip(c[r]+(q["ceiling_d"][b]-c[r])*sig(e),1e-4,1-1e-4); v=m*(1-m)
        return (y[r]-m)/np.sqrt(4*q["sigma_b"][b]**2*v+np.where(N[r]>0,v/np.maximum(N[r],1),0))
    fit=lambda g,x0,lo=-np.inf:least_squares(g,np.maximum(x0,lo),loss="soft_l1",max_nfev=60,bounds=(lo,np.inf)).x
    tA,tD=q["tau_A"],float(q["tau_CD"]); L=Path  # noqa
    for it in range(4):
        th=theta()
        for b in newb:
            r=np.flatnonzero(Bi==b); q["sigma_b_z"][b]=0; q["sigma_b"][b]=np.exp(float(q["sigma_b_mu"]))
            x=fit(lambda x:np.r_[res(th[Mi[r]],r,x[:4]*tA,x[4]*tD),x],np.r_[q["A_z"][b],q["D_z"][b]],np.r_[[.02]*4,-np.inf]); q["A_z"][b]=x[:4]; q["A"][b]=x[:4]*tA; q["D_z"][b]=x[4]; q["D"][b]=x[4]*tD
            k=np.sqrt(np.mean(res(th[Mi[r]],r)**2)); z=np.clip(np.log(max(k,.3))/float(q["sigma_b_tau"]),-2,2.5); q["sigma_b_z"][b]=z; q["sigma_b"][b]=min(np.exp(float(q["sigma_b_mu"])+float(q["sigma_b_tau"])*z),.45); q["phi_b"][b]=1/(4*q["sigma_b"][b]**2)-1
        for i in lone:
            r=np.flatnonzero(Mi==free[i]); q["theta_skew"][i]=fit(lambda x:np.r_[res(x[None],r),x],q["theta_skew"][i])
        for k in newnode:
            rows=np.flatnonzero(node==k); mod=row[rows]; r=np.flatnonzero(np.isin(Mi,mod)); off=dict(zip(mod,(means+osd*q["lin_offset_z"])[grp[rows]])); O=np.stack([off[m] for m in Mi[r]])
            mu0=psi[par[k]]+dr*dt[dn[k]] if par[k]>=0 else np.zeros(4); sd=sp*np.sqrt(dt[dn[k]]) if par[k]>=0 else np.ones(4)
            psi[k]=mu0+sd*fit(lambda x:np.r_[res(mu0+sd*x+O,r),x],(psi[k]-mu0)/sd)
        for g in newgrp:
            mod=row[grp==g]; r=np.flatnonzero(np.isin(Mi,mod)); b0=psi[node[grp==g][0]]+means[g]; q["lin_offset_z"][g]=fit(lambda x:np.r_[res(b0+osd*x[None],r),x],q["lin_offset_z"][g])
    for k,j in dn.items(): q["lin_delta_z"][j]=(psi[k]-psi[par[k]]-dr*dt[j])/(sp*np.sqrt(dt[j]))
    for k in range(len(Bm)):
        if par[k]<0: q["lin_base"][ch[k]]=psi[k]
    q["theta_skew"][len(free):]=q["lin_base"]; q["theta"][:]=theta()
    print("start",s,"largest step (sd)",np.abs(q["lin_delta_z"]).max().round(2),{n["bench"][b]:(q["A"][b].round(2).tolist(),round(float(q["D"][b]),2),round(float(q["sigma_b"][b]),3)) for b in newb},flush=True)
new=xr.open_dataset(T,group="posterior")                              # inside the support: every variable that is always positive there is positive here
for v in ds.data_vars:
    if v!="theta" and float(new[v].min())>0: assert (ds[v].values>0).all(), (v,float(ds[v].min()))
print("positive variables checked",[v for v in ds.data_vars if float(new[v].min())>0])
assert all(np.isfinite(ds[v].values).all() for v in ds.data_vars); ds.to_netcdf(S+"starts_DA_fit.nc",group="posterior",mode="w")
