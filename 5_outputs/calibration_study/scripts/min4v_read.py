import numpy as np, xarray as xr, glob
R="../traces_backup/flagship_20261215_min4v/"
T="5_outputs/data20261215/mirt_lineageprior_lineagebm/"
F=T+"trace_mirt_k4_lineageprior_lineagebm.nc"
def show(tag,p):
    s=xr.open_dataset(p,group="sample_stats"); 
    if tag=="restart": print(sorted(s.data_vars), dict(s.sizes))
    lp=s.get("logp",s.get("lp")).values; acc=s["mean_tree_accept" if "mean_tree_accept" in s else "acceptance_rate"].values
    st=s["step_size"].values; n=s["n_steps"].values; dv=s["diverging"].values
    for c in range(lp.shape[0]) if lp.shape[0]<3 else []:
        print(tag,"draws",lp.shape[1],"logp",np.quantile(lp[c],[0,.05,.5,.95,1]).round(0),"acc",acc[c].mean().round(3),"step",np.median(st[c]).round(4),"steps",n[c].mean().round(0),"div",dv[c].sum())
        print("   by fifths: logp",[int(np.median(x)) for x in np.array_split(lp[c],5)],"acc",[round(float(x.mean()),2) for x in np.array_split(acc[c],5)])
    return lp,acc,st,n,dv
for k in("restart","fresh"): show(k,R+k+"/"+F)
lp,acc,st,n,dv=show("all",F); print("main trace chains",lp.shape)
keep=[c for c in range(lp.shape[0]) if c!=24] if lp.shape[0]==50 else range(lp.shape[0])
m=np.median(lp[keep],1); print("49 sound: chain medians logp",np.quantile(m,[0,.05,.5,.95,1]).round(0),"acc",np.quantile(acc[keep].mean(1),[0,.5,1]).round(3),"step",np.quantile(np.median(st[keep],1),[0,.5,1]).round(4),"steps",np.quantile(n[keep].mean(1),[0,.5,1]).round(0),"div per chain",np.quantile(dv[keep].sum(1),[0,.5,1]))
