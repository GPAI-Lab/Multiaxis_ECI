import sys,os,runpy,numpy as np
import nutpie
from scipy.special import expit,betaln,gammaln
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
os.environ["MX_FLOOR_CENSOR"]="1"; os.environ["MX_NOISE_GAMMA"]="1"
def build(v):
    os.environ["MX_NOISE_SHARE"]=v
    sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(""),build("gamma"); V=lambda m:[m.rvs_to_values[v] for v in m.free_RVs]
def ab(m):
    o=m["obs"].owner; x=[x for x in o.inputs if getattr(x,"ndim",0)==1 and x.type.dtype.startswith("float")][-4:][:2]
    return m.compile_fn(m.replace_rvs_by_values(x),inputs=V(m),on_unused_input="ignore")
L=lambda m:m.compile_fn(m.logp(vars=[m["obs"]],sum=False)[0],inputs=V(m),on_unused_input="ignore")
f0,f1,a0,a1,lp,g=L(m0),L(m1),ab(m0),ab(m1),m1.compile_logp(),m1.compile_dlogp(); sb=m1.compile_fn(m1.replace_rvs_by_values([m1["sigma_b"]]),inputs=V(m1),on_unused_input="ignore")
from multiaxis_eci.models import mirt
ip=m1.initial_point(); rng=np.random.default_rng(0); kr=[k for k in ip if "noise_rho" in k][0]; kg=[k for k in ip if "noise_gamma" in k][0]
print("> free",len(ip),"z",ip["affinity_z"].shape)
for t in range(3):
    q={x:v+.3*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}; q["affinity_z"]=rng.standard_normal(ip["affinity_z"].shape); q[kg]=np.array(np.log(.82/1.18)); q0={k:v for k,v in q.items() if k not in (kr,"affinity_z")}
    q[kr]=np.array(-35.); print("> rho~0 max diff",np.abs(np.asarray(f0(q0))-np.asarray(f1(q))).max())
    for r in (.1,.4,.9):
        q[kr]=np.array(np.log(r/(1-r))); A,B=a1(q); A0,B0=a0(q0); m,mu=A/(A+B),A0/(A0+B0); moved=np.abs(m-mu)>1e-9
        s=lambda A,B:np.sqrt((A/(A+B))*(B/(A+B))/(1+A+B)); f=lambda x:(4*x*(1-x))**.82
        ratio=s(A,B)/f(m)/(s(A0,B0)/f(mu)); ok=(4*m*(1-m)>4e-4)&(4*mu*(1-mu)>4e-4)
        print(">  rho",r,"moved",moved.sum(),"own sd ratio, moved",np.quantile(ratio[moved&ok],[0,1]).round(4),"want",round(np.sqrt(1-r),4),"others",np.quantile(ratio[~moved&ok],[0,1]).round(6),"logp",float(np.round(lp(q),1)),"grad ok",np.isfinite(g(q)).all())
    # sd of the shift over z, against sqrt(rho) s(mu)
    q[kr]=np.array(np.log(.4/.6)); Z=[]
    for _ in range(60): q["affinity_z"]=rng.standard_normal(ip["affinity_z"].shape); A,B=a1(q); Z.append(A/(A+B))
    sd=np.std(Z,0); r=sd/(np.sqrt(.4)*s(A0,B0)); k=moved&ok; print(">  shift sd / sqrt(rho) s(mu): median",np.median(r[k]).round(3),"5-95%",np.quantile(r[k],[.05,.95]).round(2))
