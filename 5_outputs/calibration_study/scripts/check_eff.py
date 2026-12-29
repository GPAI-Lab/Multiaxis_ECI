"""Checks of MX_NOISE_SHARE=effort: rho -> 0 gives back the gamma model; the graph equals an independent numpy filter; gradient against
finite differences; random starts."""
import sys,os,runpy,time,numpy as np
import nutpie
from pathlib import Path
from scipy.special import expit
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
from multiaxis_eci import config
config.RESULTS_DIR=Path(S+"alt2")
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
from multiaxis_eci.models import mirt
orig=mirt.build_mirt_model
os.environ.update(MX_FLOOR_CENSOR="1",MX_NOISE_GAMMA="1")
keep={}; ec=mirt.effort_chains
def ec2(data,lin): keep["d"]=data; keep["steps"]=ec(data,lin); return keep["steps"]
mirt.effort_chains=ec2
def build(v):
    os.environ["MX_NOISE_SHARE"]=v
    sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(""),build("effort"); V=lambda m:[m.rvs_to_values[v] for v in m.free_RVs]
def ab(m):
    o=m["obs"].owner; x=[x for x in o.inputs if getattr(x,"ndim",0)==1 and x.type.dtype.startswith("float")][-4:][:2]
    return m.compile_fn(m.replace_rvs_by_values(x),inputs=V(m),on_unused_input="ignore")
a0,a1=ab(m0),ab(m1); lp0,lp,g=m0.compile_logp(),m1.compile_logp(),m1.compile_dlogp(); sb=m1.compile_fn(m1.replace_rvs_by_values([m1["sigma_b"]]),inputs=V(m1),on_unused_input="ignore")
ip=m1.initial_point(); kr=[k for k in ip if "noise_rho" in k][0]; kg=[k for k in ip if "noise_gamma" in k][0]; rng=np.random.default_rng(0); d=keep["d"]; st=keep["steps"]
print("> free params",sum(np.size(v) for v in ip.values()),"| steps",[len(r) for r,_ in st],"| scores",sum(len(r) for r,_ in st),"unique",len(np.unique(np.concatenate([r for r,_ in st]))))
nm=d.mlookup.sort_values("model_idx")["model"].astype(str).to_numpy(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].astype(str).to_numpy()
for i in (0,3,200): print(">  chain",[(nm[d.model_idx[r[i]]],bn[d.bench_idx[r[i]]],None if gg is None else float(gg[i])) for r,gg in st if len(r)>i][:6])
import pandas as pd
f=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/benchmark_n_items_fitted.csv"); 
# plain numpy filter, one group at a time
def ref(mu,sig,gam,rho,N,y):
    out,sh=mu.copy(),np.ones(len(mu)); fv=lambda x:max(4*x*(1-x),4e-4); s=lambda x,j:sig[j]*fv(x)**gam
    for i in range(len(st[0][0])):
        m=0.;P=1.
        for t,(r,gg) in enumerate(st):
            if len(r)<=i: break
            j=r[i]; x=mu[j]
            if t: c=rho**gg[i]; m=c*m; P=max(c*c*P+1-c*c,1e-4); l=np.log(x/(1-x))+np.clip(s(x,j)/(fv(x)/4)*m,-30,30); x=1e-9+(1-2e-9)*expit(l)
            out[j]=x; sh[j]=P; v=max(x*(1-x),1e-4); own=min(s(x,j)**2*P,v); var=own+((v-own)/N[j] if N[j]>0 else 0); q=.5*(x+y[j]); m+=P*s(x,j)/var*(y[j]-x)*s(x,j)/s(q,j); P=P*(1-min(s(x,j)**2*P/var,1))
    return out,sh
N=None
for o in m1["obs"].owner.inputs:
    v=getattr(o,"data",None)
    if v is not None and np.ndim(v)==1 and len(v)==d.n_obs and np.nanmax(v)>1.5 and N is None: N=np.asarray(v,float)
y=np.asarray(d.scores,float); assert N is not None
for t in range(3):
    q={x:v+.25*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}; G=.8; q[kg]=np.array(np.log(G/(2-G))); q0={k:v for k,v in q.items() if k!=kr}; A0,B0=a0(q0); mu=A0/(A0+B0); sg=sb(q); sg=np.asarray(sg[0] if isinstance(sg,(list,tuple)) else sg)[d.bench_idx]
    q[kr]=np.array(-40.); A,B=a1(q); print("> rho~0: max |mean - base|",np.abs(A/(A+B)-mu).max(),"max relative precision gap",np.abs((A+B)/(A0+B0)-1).max())
    for r in (.5,.9,.97):
        q[kr]=np.array(np.log(r/(1-r))); A,B=a1(q); m,sh=ref(mu,sg,G,r,N,y); ph=np.maximum(4*m*(1-m),4e-4)**(1-2*G)/(4*sg**2*sh)-1
        print(">  rho",r,"mean gap",np.abs(A/(A+B)-m).max(),"precision gap",np.abs((A+B)/ph-1).max(),"logp",round(float(lp(q)),1),"base",round(float(lp0(q0)),1))
    q[kr]=np.array(np.log(.8/.2)); gr=g(q); names=[v.name for v in V(m1)]; sizes=[np.size(q[n]) for n in names]; off=np.r_[0,np.cumsum(sizes)]
    if t:
        e=1e-5; w=[]
        for n in names:
            u=rng.standard_normal(np.shape(q[n])); a={**q,n:q[n]+e*u}; b={**q,n:q[n]-e*u}; fd=(float(lp(a))-float(lp(b)))/(2*e); an=float((gr[off[names.index(n)]:off[names.index(n)+1]]*np.ravel(u)).sum()); w.append((abs(fd-an)/(1+abs(an)),n,round(an,2)))
        print(">  gradient: worst relative gap",[(f"{x[0]:.1e}",x[1],x[2]) for x in sorted(w)[-3:]])
t0=time.time(); [g(q) for _ in range(200)]; print("> gradient ms",round((time.time()-t0)*5,2))
w=np.array(np.log(.15)); J=[{k:rng.uniform(-1,1,np.shape(v)) for k,v in ip.items()} for _ in range(100)]
fix={kg:np.array(np.log(.5/1.5)),"sigma_b_mu":w}
def ev(n,c):
    X=[{k:np.asarray(c.get(k,v))+(0 if k in c else j[k]) for k,v in ip.items()} for j in J]; L=np.array([float(lp(x)) for x in X]); ok=np.isfinite(L); Nn=np.array([np.abs(g(x)).max() for x,o in zip(X,ok) if o])
    print(f"> start {n:22s} impossible {(~ok).sum()} | logp median {np.median(L[ok]):.3g} worst {L[ok].min():.3g} | largest gradient median {np.median(Nn):.2g} worst {Nn.max():.2g}")
ev("rho jittered",fix); ev("rho .5 fixed",{**fix,kr:np.array(0.)}); ev("rho .2 fixed",{**fix,kr:np.array(np.log(.25))})
