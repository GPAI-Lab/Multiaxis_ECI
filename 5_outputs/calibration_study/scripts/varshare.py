import sys,warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np,xarray as xr
from scipy.special import expit
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.models import mirt
B="5_outputs/data20261215/mirt_lineageprior_lineagebm"
def go(tag,kind):
    tr=Path(f"{B}{tag}_k1/trace_mirt_k1_lineageprior_lineagebm{tag}.nc"); f=il.load_fit(tr,[0,1,2,3,4,5]); ix=np.linspace(0,f["S"]-1,300).astype(int); d=f["data"]; b,m=d.bench_idx,d.model_idx
    A,th,D,c,ph=f["A"][ix][:,b,0],f["theta"][ix][:,m,0],f["D"][ix][:,b],f["ceil"][ix][:,b],f["phi"][ix]; ab=A*th; af=np.zeros_like(ab)
    if kind:
        p=xr.open_dataset(tr,group="posterior"); fl=lambda v:p[v].values[:6].reshape(-1,*p[v].shape[2:])[ix]
        if kind=="affinity": u,_=mirt.affinity_units(d,f["lin"]); af=fl("affinity_tau")[:,None]*fl("affinity_z")[:,u]
        else: g,_=mirt.relbench_groups(d,f["lin"]); af=np.where(g>=0,fl("relbench_tau")[:,None]*fl("relbench_z")[:,np.maximum(g,0)],0)
    n=np.bincount(b)
    def wv(x): mu=np.stack([np.bincount(b,r,len(n))/n for r in x]); return ((x-mu[:,b])**2).mean(1).mean()
    y=d.scores; mua=f["c"]+(c-f["c"])*expit(ab-D); muf=f["c"]+(c-f["c"])*expit(ab+af-D); ym=np.bincount(b,y)/n; tot=((y-ym[b])**2).sum()
    r2=lambda q:1-((y-q.mean(0))**2).sum()/tot
    print(f"> {tag or 'base':10s} var logit within benchmark: abilities {wv(ab):.3f} affinity {wv(af):.3f} | R2 of scores within benchmark: abilities alone {r2(mua):.4f} with affinity {r2(muf):.4f} | median sigma_b {np.median(1/(2*np.sqrt(ph.mean(0)+1))):.4f}")
    return dict(zip(d.mlookup.sort_values('model_idx')['model'],f["theta"][ix][:,:,0].mean(0)))
a=go("",None); 
for t,k in [x.split(":") for x in sys.argv[1:]]:
    q=go(t,k); M=sorted(set(a)&set(q)); x,y=np.array([a[i] for i in M]),np.array([q[i] for i in M]); print(">  abilities vs base: corr",np.corrcoef(x,y)[0,1].round(4),"sd ratio",(y.std()/x.std()).round(3))
