"""Posterior predictive check of residual correlation between two scores on the SAME benchmark, by the
relation of the two models. Given theta and the benchmark parameters the model says independent, so the
mean product of standardised residuals is 0; tau2 = the same product on the logit scale (delta method)."""
import sys, json
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from multiaxis_eci.analysis.fitspec import FitSpec
from multiaxis_eci.ppc import boundary_mask, posterior_predictive_mirt, _pull_flat
tr=Path(sys.argv[1]); CH=[int(c) for c in sys.argv[2].split(",")] if sys.argv[2]!="all" else None; out=sys.argv[3]; S=200
KEEP=["A","theta","theta_pos","alpha","D","phi_b","sigma_b","ceiling_d"]
with xr.open_dataset(tr,group="posterior") as post:
    spec=FitSpec.from_trace(az.InferenceData(posterior=post),tr); kv=[v for v in KEEP if v in post]
idata=spec.open_posterior(keep=kv,chains=CH,path=tr,log_lik=False)
data,floor_c,n_eff=spec.load_data(idata); bn=spec.binomial_n(data)
mu=np.clip(posterior_predictive_mirt(idata,data,floor_c=floor_c,n_eff=n_eff,max_draws=S,binomial_n=bn,return_mean=True),1e-9,1-1e-9)
phi,ceil=_pull_flat(idata.posterior,["phi_b","ceiling_d"],S)
b=np.asarray(data.bench_idx); m=np.asarray(data.model_idx); y=np.asarray(data.scores,float)
phi=phi[:,b]; d=ceil[:,b]; c=np.zeros(len(b)) if floor_c is None else np.asarray(floor_c)[b]
n=np.asarray(bn,float); it=np.isfinite(n)&(n>0); rho=1/(phi+1)
var=mu*(1-mu)*np.where(it,(1+(np.where(it,n,1)-1)*rho)/np.where(it,n,1),rho)
z=(y-mu)/np.sqrt(var)
sg=np.clip((mu-c)/(d-c),1e-6,1-1e-6); slope=(d-c)*sg*(1-sg); lz=(y-mu)/slope
rng=np.random.default_rng(1); p=rng.beta(mu*phi,(1-mu)*phi); yr=p.copy()
yr[:,it]=rng.binomial(np.rint(n[it]).astype(int),p[:,it])/np.rint(n[it])
zr=(yr-mu)/np.sqrt(var)
names=data.mlookup.sort_values("model_idx")["model"].to_numpy(); ben=data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
L=pd.read_csv(tr.parent/"lineage_map_fitted.csv").drop_duplicates("raw_string").set_index("raw_string")
node=pd.Series(names).map(L.node); chain=pd.Series(names).map(L.chain); org=pd.Series(names).map(L.vendor)
rel=np.where(node.isna()|(node=="(independent)"),names,chain.fillna("").astype(str)+"|"+node.astype(str))
chain=chain.fillna(pd.Series(names)).to_numpy(); org=org.fillna(pd.Series(names)).to_numpy()
ok=~boundary_mask(data)&(mu.mean(0)>.02)&(mu.mean(0)<.98)
steep=(slope.mean(0)>.08)
rows=[]
for bb in np.unique(b):
    ii=np.flatnonzero((b==bb)&ok)
    if len(ii)<2: continue
    i,j=np.triu_indices(len(ii),1); i,j=ii[i],ii[j]; mi,mj=m[i],m[j]
    r=np.select([rel[mi]==rel[mj],chain[mi]==chain[mj],org[mi]==org[mj]],[0,1,2],3)
    for q in range(4):
        s=r==q
        if s.any():
            I,J=i[s],j[s]; st=steep[I]&steep[J]
            rows.append((bb,q,s.sum(),(z[:,I]*z[:,J]).sum(1).mean(),(zr[:,I]*zr[:,J]).sum(1).mean(),st.sum(),(lz[:,I[st]]*lz[:,J[st]]).sum(1).mean() if st.any() else 0))
R=pd.DataFrame(rows,columns=["b","q","n","obs","rep","nst","l2"]); lab=["same release","same chain, other release","same org, other chain","other org"]
rb=np.random.default_rng(2)
print(tr.parent.name,"noise sd in logit (steep cells, median)",round(float(np.median((np.sqrt(var)/slope).mean(0)[steep])),3))
for q in range(4):
    x=R[R.q==q]; bs=[]; bt=[]
    for _ in range(2000):
        k=rb.integers(len(x),size=len(x)); bs.append(x.obs.values[k].sum()/x.n.values[k].sum()); bt.append(x.l2.values[k].sum()/max(x.nst.values[k].sum(),1))
    print(f"  {lab[q]:28s} pairs {x.n.sum():7d} corr {x.obs.sum()/x.n.sum():+.3f} [{np.quantile(bs,.05):+.3f},{np.quantile(bs,.95):+.3f}] rep {x.rep.sum()/x.n.sum():+.3f} | logit cov {x.l2.sum()/x.nst.sum():+.4f} [{np.quantile(bt,.05):+.4f},{np.quantile(bt,.95):+.4f}]")
pd.DataFrame({"model":names[m],"benchmark":ben[b],"release":rel[m],"chain":chain[m],"org":org[m],"z":z.mean(0),"lz":lz.mean(0),"steep":steep,"ok":ok,"mu":mu.mean(0),"n_items":n}).to_csv(out,index=False)
