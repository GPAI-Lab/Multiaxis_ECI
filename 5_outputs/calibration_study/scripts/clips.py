import sys,warnings,glob; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import beta
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.ppc import boundary_mask
cl=pd.read_csv(glob.glob("1_curated/*clip*")[0]).rename(columns={"model_version":"model"}); print("> cols",list(cl.columns),len(cl))
f=il.load_fit(Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/trace_mirt_k1_lineageprior_lineagebm.nc"),[0,1,2,3,4,5]); ix=np.linspace(0,f["S"]-1,150).astype(int); d=f["data"]; b,m=d.bench_idx,d.model_idx
nm=d.mlookup.sort_values("model_idx")["model"].to_numpy()[m]; bn=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()[b]; y=np.asarray(d.scores,float); c=f["c"]
T=pd.DataFrame(dict(model=nm,benchmark=bn,y=y,c=c,n=f["n_items"],pit=~boundary_mask(d))); o=[x for x in cl.columns if "orig" in x][0]; t=T.reset_index().merge(cl[["model","benchmark",o]],on=["model","benchmark"]); t=t[(t.y-t.c).abs()<1e-6]; i=t["index"].to_numpy(); raw=t[o].to_numpy(float)
C,D=c[None],f["ceil"][ix][:,b]; mu=(C+(D-C)*expit(f["A"][ix][:,b,0]*f["theta"][ix][:,m,0]-f["D"][ix][:,b])); ph=f["phi"][ix][:,b]; N=np.where(f["n_items"]>0,f["n_items"],np.inf)[None]; sd=np.sqrt(mu*(1-mu)*(1/(ph+1)+(1-1/(ph+1))/N)); 
gap=t.c.to_numpy()-raw; ni=np.where(t.n>0,t.n,np.inf); bs=np.sqrt(t.c*(1-t.c)/ni).to_numpy()
print("> clipped",len(t),"in PIT",t["pit"].sum(),"| gap below floor (points) median",np.median(gap*100).round(2),"q90",np.quantile(gap*100,.9).round(1),"max",(gap.max()*100).round(1))
zb=gap/bs; k=np.isfinite(zb)&(bs>0); print("> gap in binomial sd at chance: <1",(zb[k]<1).sum(),"1-2",((zb[k]>=1)&(zb[k]<2)).sum(),"2-3",((zb[k]>=2)&(zb[k]<3)).sum(),">3",(zb[k]>=3).sum(),"of",k.sum())
z1=((t.y.to_numpy()-mu[:,i])/sd[:,i]).mean(0); z0=((raw-mu[:,i])/sd[:,i]).mean(0); print("> standardized residual clipped: mean",z1.mean().round(2),"rms",np.sqrt((z1**2).mean()).round(2),"| raw: mean",z0.mean().round(2),"rms",np.sqrt((z0**2).mean()).round(2),"raw < -2:",(z0<-2).sum())
g=t.assign(z0=z0,z1=z1,gap=gap*100).groupby("benchmark").agg(n=("y","size"),c=("c","first"),items=("n","first"),gap=("gap","median"),maxgap=("gap","max"),z0=("z0","mean"),z1=("z1","mean")); tot=T.groupby("benchmark").size(); g["share"]=(g.n/tot).round(2)
sdq=pd.Series(((y-mu)/sd)[:, :].mean(0)); g["rms_all_clip"]=[np.sqrt((sdq[T.benchmark==q]**2).mean()) for q in g.index]
zz=sdq.copy(); zz.iloc[i]=z0; g["rms_all_raw"]=[np.sqrt((zz[T.benchmark==q]**2).mean()) for q in g.index]
for l in g.sort_values("n",ascending=False).head(14).round(2).to_string().split("\n"): print(">",l)
print("> benchmarks touched",len(g)); w=t.assign(gap=gap*100,z0=z0).sort_values("z0").head(8)[["model","benchmark","c",o,"n","z0"]]
for l in w.round(3).to_string().split("\n"): print(">",l)
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"; E=[np.load(f"{S}/ex_base_{c}.npz") for c in range(6)]; import arviz as az
ld=np.concatenate([a["LD"] for a in E]).astype(float); bl=np.concatenate([a["below"] for a in E]); lw=np.asarray(az.psislw(-ld.T)[0]).T; p=(np.exp(lw)*bl).sum(0); keep=~boundary_mask(d); assert (E[0]["model"]==nm).all() and (E[0]["benchmark"]==bn).all()
kk=np.zeros(len(p),bool); kk[i]=True; print("> PIT var all",p[keep].var().round(4),"without clipped",p[keep&~kk].var().round(4),"| clipped rows: PIT mean",p[keep&kk].mean().round(2),"var",p[keep&kk].var().round(3),"n",(keep&kk).sum(),"PIT<.1",(p[keep&kk]<.1).mean().round(2))
