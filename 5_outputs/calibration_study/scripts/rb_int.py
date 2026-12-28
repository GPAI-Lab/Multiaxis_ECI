"""K=1 release x benchmark fit: PSIS-LOO with the group's z integrated out (its cavity from the sibling
scores, on a grid), instead of conditioning on the z the judged score helped to fit."""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, arviz as az, xarray as xr, pandas as pd
from scipy.special import expit, logsumexp
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.models.mirt import relbench_groups
from multiaxis_eci.ppc import boundary_mask
S=sys.argv[1]; tr=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_relbench_k1/trace_mirt_k1_lineageprior_lineagebm_relbench.nc")
CH=[0,1,2,3]; f=il.load_fit(tr,CH); p=xr.open_dataset(tr,group="posterior").isel(chain=CH); d=f["data"]; n=d.n_obs; T=f["S"]; ix=np.arange(0,T,2)
tau=p["relbench_tau"].values.reshape(T)[ix].astype(float); z=p["relbench_z"].values.reshape(T,-1)[ix].astype(float); gid,G=relbench_groups(d,f["lin"]); has=gid>=0
g=lambda v:v[ix]; b=d.bench_idx
e0=(g(f["A"])[:,b]*g(f["theta"])[:,d.model_idx]).sum(-1)-g(f["D"])[:,b]; phi=g(f["phi"])[:,b]; ce=g(f["ceil"])[:,b]
ll=lambda e,o:il.obs_loglik(e,f["c"][o],phi[:,o],f["n_items"][o],f["k"][o],f["y"][o],ce[:,o])
al=np.arange(n); eta=e0+np.where(has,tau[:,None]*z[:,np.where(has,gid,0)],0); cond=ll(eta,al)
st=xr.open_dataset(tr,group="log_likelihood")["obs"].isel(chain=CH).values.reshape(T,-1)[ix]; print("reproduces the trace, max gap",np.abs(cond-st).max())
X,W=np.polynomial.hermite_e.hermegauss(31); W=np.log(W/np.sqrt(2*np.pi)); c=np.flatnonzero(has)
L=np.stack([ll(e0[:,c]+tau[:,None]*x,c) for x in X],-1)                 # (S, cells, Q)
tot=np.zeros((len(ix),G,len(X))); np.add.at(tot,(slice(None),gid[c]),L); cav=tot[:,gid[c]]-L+W; cav-=logsumexp(cav,axis=-1,keepdims=True)
integ=cond.copy(); integ[:,c]=logsumexp(cav+L,axis=-1)
rng=np.random.default_rng(0); cum=np.cumsum(np.exp(cav),-1); q=np.minimum((rng.uniform(size=cum.shape[:2])[...,None]>cum).sum(-1),len(X)-1); ei=eta.copy(); ei[:,c]=e0[:,c]+tau[:,None]*X[q]
def draw(e):
    mu=np.clip(f["c"]+(ce-f["c"])*expit(e),1e-12,1-1e-12); y=rng.beta(mu*phi,(1-mu)*phi); it=f["n_items"]>0; N=np.maximum(np.rint(f["n_items"][it]).astype(int),1); y[:,it]=rng.binomial(N,y[:,it])/N; return y
def ps(l,y):
    lw,k=az.psislw(-l.T); w=np.exp(np.asarray(lw).T); o=np.asarray(d.scores,float); t=rng.uniform(size=y.shape); return logsumexp(np.log(w)+l,axis=0),np.asarray(k),np.clip((w*((y<o)+t*(y==o))).sum(0),0,1)
ec,kc,pc=ps(cond,draw(eta)); en,kn,pn=ps(integ,draw(ei)); keep=~boundary_mask(d)
nm=d.mlookup.sort_values("model_idx")["model"].to_numpy()[d.model_idx]; bn=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()[b]
x=pd.DataFrame(dict(model=nm,benchmark=bn,g=has,ec=ec,en=en,kc=kc,kn=kn,pc=pc,pn=pn))[keep].merge(pd.read_csv(S+"/k1_base.csv")[["model","benchmark","elpd_i","pareto_k"]],on=["model","benchmark"])
for l,v in (("z conditioned",x.ec),("z integrated",x.en)):
    e=v-x.elpd_i; print(l,"vs base:",round(e.sum(),1),"+-",round(np.sqrt(len(e))*e.std(),1),"| grouped",round(e[x.g].sum(),1),"singleton",round(e[~x.g].sum(),1))
print("k>.7 grouped",(x.kc[x.g]>.7).sum(),"->",(x.kn[x.g]>.7).sum(),"base",(x.pareto_k[x.g]>.7).sum())
for l,m in (("all",x.g|True),("grouped",x.g),("singleton",~x.g)): print(f"  {l:10s} var cond {((x.pc[m]-.5)**2).mean():.4f} int {((x.pn[m]-.5)**2).mean():.4f} in90 int {((x.pn[m]>.05)&(x.pn[m]<.95)).mean():.3f}")
