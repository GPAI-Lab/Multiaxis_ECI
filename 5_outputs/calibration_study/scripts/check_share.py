"""Builds the model that fit.py would sample, base and shared-noise, by stopping at the sampler call."""
import sys,os,runpy,numpy as np,pymc as pm
os.environ.pop("MX_NOISE_SHARE",None)
import nutpie
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=pm.modelcontext(None) if not a or not isinstance(a[0],pm.Model) else a[0]; raise Stop
def build(share):
    os.environ["MX_NOISE_SHARE"]="1" if share else ""
    nutpie.compile_pymc_model=grab
    sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(False),build(True); print("new free variables",sorted({v.name for v in m1.free_RVs}-{v.name for v in m0.free_RVs}),"units",m1["affinity_z"].eval().shape)
rng=np.random.default_rng(0); ip0=m0.initial_point(); ip1=m1.initial_point()
o0=m0["obs"]; f0=m0.compile_fn(m0.logp(vars=[o0],sum=False)[0],inputs=m0.value_vars,point_fn=True) if False else m0.compile_logp(vars=[o0]); f1=m1.compile_logp(vars=[m1["obs"]])
g1=m1.compile_dlogp()
for t in range(3):
    j={k:v+.1*rng.standard_normal(np.shape(v)) for k,v in ip0.items()}; q={**{k:j[k] for k in ip0},**{k:v for k,v in ip1.items() if k not in ip0}}
    n=[k for k in q if k.startswith("noise_rho")][0]
    a=f0(j); q["affinity_z"]=rng.standard_normal(np.shape(ip1["affinity_z"])); q[n]=np.array(-40.); b=f1(q); q[n]=np.array(0.); c=f1(q); print("loglik base",round(float(a),4),"| rho=0",round(float(b),4),"| rho=.5",round(float(c),1),"grad finite",np.isfinite(g1(q)).all())
from scipy.special import expit,logit
for s in (.03,.06,.12):
    for mu in (.5,.8,.95):
        r=[]
        for rho in (0,.3,.6):
            z=4*np.sqrt(rho)*s*rng.standard_normal(400000); m=expit(logit(mu)+z); ph=1/(4*(1-rho)*s*s)-1; y=rng.beta(m*ph,(1-m)*ph); y2=rng.beta(m*ph,(1-m)*ph); r.append(f"rho {rho}: sd {y.std():.4f} corr {np.corrcoef(y,y2)[0,1]:.2f}")
        print("sigma_b",s,"mu",mu,"|"," | ".join(r))
