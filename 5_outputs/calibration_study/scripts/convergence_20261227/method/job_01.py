import xarray as xr
post=xr.open_dataset(T,group="posterior"); ss=xr.open_dataset(T,group="sample_stats")
names=[v.name for v in m.value_vars]; shp=[tuple(int(k) for k in c.initial_point_func and np.shape(m.initial_point()[v])) for v in names]
sizes=[int(np.prod(s)) if s else 1 for s in shp]; off=np.concatenate([[0],np.cumsum(sizes)]); sl={v:slice(off[i],off[i+1]) for i,v in enumerate(names)}; shape=dict(zip(names,shp))
print({v:(sl[v].start,shape[v]) for v in names}, off[-1])
from multiaxis_eci import data as Dm
best=Dm.load_observed_best(data); b0=np.full(data.n_benchmarks,-np.inf); np.maximum.at(b0,np.asarray(data.bench_idx),np.asarray(data.scores,float)); best=np.fmax(b0,np.asarray(best,float)); upper=np.maximum(np.clip(1-best,0,1),1e-6)
def lgt(x,lo,hi): p=np.clip((x-lo)/(hi-lo),1e-7,1-1e-7); return np.log(p)-np.log1p(-p)
def load(ch,draws):
    X=np.zeros((len(draws),n))
    for v in names:
        base=v.replace("_log__","").replace("_interval__",""); x=post[base].isel(chain=ch,draw=draws)
        x=x.transpose("draw",*[d for d in post[base].dims if d not in("chain","draw")]).values.astype(np.float64).reshape(len(draws),-1)
        if v.endswith("_log__"): x=np.log(np.maximum(x,1e-300))
        elif v=="ceiling_gap_raw_interval__": x=lgt(x,0,upper)
        elif v=="noise_rho_interval__": x=lgt(x,0,1)
        elif v=="noise_kappa_interval__": x=lgt(x,0,.99)
        X[:,sl[v]]=x
    return X
for ch in (0,30):
    X=load(ch,[0,500,999]); L=ss["logp"].isel(chain=ch,draw=[0,500,999]).values
    for x,l in zip(X,L):
        t=time.time(); q,g=lpg(x); print(ch,"recomputed",round(q,2),"saved",round(float(l),2),"diff",round(q-float(l),3),"grad norm",round(np.linalg.norm(g),1),round((time.time()-t)*1e3,1),"ms")
