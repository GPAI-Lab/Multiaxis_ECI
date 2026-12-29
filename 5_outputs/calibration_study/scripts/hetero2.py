"""hetero.py on four fits, peers taken from OTHER releases (or, for release groupings, other benchmarks), and what the PIT would become."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import norm
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib"; C=pd.read_pickle(S+"/resid_cov.pkl"); eps=1/1600
cov=["rel","chain_","org","category","source","feed","half","effort","think"]
def load(n):
    if n=="new": d=C.copy(); return d[d.keep]
    if n in ("base_g","cens"): d=C.copy(); d["pit"]=d["pit_"+n]; return d[d.keep]
    q=np.load(f"{S}/{n}.npz",allow_pickle=True); d=pd.DataFrame({k:q[k] for k in ("model","benchmark","keep")}); d["pit"]=q["pint"]; m=C.drop_duplicates("model").set_index("model")
    d=d.merge(C[["model","benchmark","source","feed","category"]],on=["model","benchmark"],how="left"); 
    for c in ("rel","chain_","org","half","effort","think"): d[c]=d.model.map(m[c])
    d=d[d.keep&d.source.notna()&d.rel.notna()&np.isfinite(d.pit)]; return d
LAM=np.array([.5,1,2,4,8,16,32,64,128,256,512,2048]); fac=lambda x:pd.factorize(x)[0]
def run(n):
    e=load(n).reset_index(drop=True); z=norm.ppf(e.pit.clip(eps,1-eps)).to_numpy() if hasattr(norm.ppf(e.pit.clip(eps,1-eps)),"to_numpy") else norm.ppf(e.pit.clip(eps,1-eps)); s0=z.var(); R=fac(e.rel); rng=np.random.default_rng(0); W=[np.bincount(rng.integers(0,R.max()+1,R.max()+1),minlength=R.max()+1) for _ in range(300)]; se=lambda x:np.std([np.dot(w,np.bincount(R,x)) for w in W])
    b,o,cat,src=e.benchmark.astype(str),e.org.astype(str),e.category.astype(str),e.source.astype(str); ch=e.chain_.fillna(e.rel).astype(str)
    G={"org x benchmark":(o+"|"+b,e.rel),"org x category":(o+"|"+cat,e.rel),"lineage x benchmark":(ch+"|"+b,e.rel),"lineage x category":(ch+"|"+cat,e.rel),"release x category":(e.rel+"|"+cat,e.benchmark),"release":(e.rel,e.benchmark),"benchmark x source":(b+"|"+src,e.rel),"benchmark x half-year":(b+"|"+e.half.astype(str),e.rel),"category x half-year":(cat+"|"+e.half.astype(str),e.rel),"benchmark x effort":(b+"|"+e.effort.astype(str),e.rel)}
    out={}; keepm={}
    for k,(g,x) in G.items():
        g=fac(g); h=fac(pd.Series(g).astype(str)+"#"+x.astype(str)); q=lambda a:np.bincount(g,a)[g]-np.bincount(h,a)[h]; cnt,sm,sq=q(np.ones(len(z))),q(z),q(z*z); mm=[-.5*(z-sm/(cnt+l))**2/s0+.5*z*z/s0 for l in LAM]; ss=[]
        for l in LAM: v=(sq+l*s0)/(cnt+l); ss.append(-.5*np.log(v/s0)-.5*z*z/v+.5*z*z/s0)
        i,j=np.argmax([a.sum() for a in mm]),np.argmax([a.sum() for a in ss]); out[k]=(f"{mm[i].sum():.0f}+-{se(mm[i]):.0f}",f"{ss[j].sum():.0f}+-{se(ss[j]):.0f}"); keepm[k]=(sm/(cnt+LAM[i]),np.sqrt((sq+LAM[j]*s0)/(cnt+LAM[j])/s0))
    st=lambda z:dict(sd=round(z.std(),3),core50=round((np.abs(z)<.6745).mean(),3),cov90=round((np.abs(z)<1.645).mean(),3),cov98=round((np.abs(z)<2.326).mean(),3),kurt=round(pd.Series(z).kurt(),2),var=round(norm.cdf(z).var(),4))
    z1=(z-keepm["org x benchmark"][0]); s=keepm["release"][1]*keepm["lineage x benchmark"][1]; z2=z1/s; 
    print(n,len(z),"now",st(z),"\n    scale only",st(z/s),"\n    scale + org mean",st(z2/1)); return out
T={n:run(n) for n in ("new","cens","int_k1_0","int_k4_0")}
for w,t in ((0,"MEAN shared with other releases / benchmarks"),(1,"SCALE")): print("\n"+t); print(pd.DataFrame({n:{k:v[w] for k,v in o.items()} for n,o in T.items()}).to_string())
