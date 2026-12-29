import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"; d=pd.read_pickle(S+"/resid_cov.pkl"); q=np.load(S+"/fx_floorcens_gammashare_1_0.npz"); P="5_outputs/data20261215/"
sb=pd.Series(np.exp(np.log(q["sigma_b"]).mean(0)),index=sorted(set(d.benchmark)) if q["sigma_b"].shape[1]==d.benchmark.nunique() else None); 
import xarray as xr,glob
T=glob.glob(S+"/gs14/*/trace*.nc")[0]; post=xr.open_dataset(T,group="posterior"); sb=np.exp(np.log(post.sigma_b).mean(("chain","draw"))).to_series(); ga,rh=float(post.noise_gamma.mean()),float(post.noise_rho.mean())
s2=(d.benchmark.map(sb)*(4*d.mu*(1-d.mu)).clip(4e-4)**ga)**2; bi=np.where(d.N>0,d.mu*(1-d.mu)/d.N.where(d.N>0,1),0); d["bin_share"]=bi/(bi+s2*np.where(d["size"]>1,1-rh,1)); d["nrel"]=d.groupby("rel").benchmark.transform("nunique"); d["steps"]=np.where(d.N>0,np.abs(d.y*d.N-np.round(d.y*d.N))>.02,False); d.to_pickle(S+"/resid_cov2.pkl")
e=d[d.keep]; R=pd.factorize(e.rel)[0]; rng=np.random.default_rng(0)
def row(m):
    z=e.z[m]; g=pd.factorize(e.rel[m])[0]; v=np.bincount(g,(z-z.mean())**2); n=np.bincount(g); b=[(lambda i:np.sqrt(v[i].sum()/n[i].sum()))(rng.integers(0,len(n),len(n))) for _ in range(300)]
    return dict(n=int(m.sum()),mean=round(z.mean(),2),sd=round(z.std(),3),sd90=f"{np.quantile(b,.05):.2f}-{np.quantile(b,.95):.2f}",var=round(e.pit[m].var(),4),core50=round((z.abs()<.6745).mean(),3),cov90=round((z.abs()<1.645).mean(),3),low1=round((z<-2.326).mean()*100,1),high1=round((z>2.326).mean()*100,1))
def tab(t,g): print("\n"+t); print(pd.DataFrame({str(k):row(g==k) for k in sorted(g.dropna().unique(),key=str)}).T.to_string())
tab("binomial share of the variance",pd.cut(e.bin_share,[-1,0,.1,.25,.5,.75,1]).astype(str).where(e.N>0,"continuous")); tab("item scores that are not k/N (several runs)",e.steps.where(e.N>0).map({True:"averaged",False:"k/N"})); tab("within binomial share >.5: averaged or not",e.steps.where((e.N>0)&(e.bin_share>.5)).map({True:"averaged",False:"k/N"}))
tab("benchmarks per release",pd.cut(e.nrel,[0,3,6,12,20,40,200])); tab("release date",pd.cut(e.date.dt.year,[2018,2022,2023,2024,2025,2026])); tab("effort",e.effort); tab("feed",e.feed); tab("variants on the benchmark",pd.cut(e["size"],[0,1,3,5,20]))
o=e.org.where(e.groupby("org").z.transform("size")>=100); tab("developer (>=100 scores)",o)
g=e.groupby("rel").z.agg(["size","std",lambda x:(x**2).mean()]); g=g[g["size"]>=15]; g.columns=["n","sd","ms"]; g["sd0"]=np.sqrt(g.ms); print("\nreleases >=15 scores:",len(g),"spread of sd (10/50/90%)",g.sd0.quantile([.1,.5,.9]).round(2).tolist(),"expected if equal",[round(float(x),2) for x in np.quantile(np.concatenate([np.sqrt((rng.choice(e.z,(50,int(n)))**2).mean(1)) for n in g.n]),[.1,.5,.9])]); print("noisiest",g.sd0.nlargest(10).round(2).to_dict()); print("cleanest",g.sd0.nsmallest(10).round(2).to_dict())
