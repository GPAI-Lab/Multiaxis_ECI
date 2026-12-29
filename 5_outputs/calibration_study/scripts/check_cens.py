import sys,os,runpy,numpy as np,pymc as pm
import nutpie
from scipy.stats import betabinom
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
def build(v):
    os.environ["MX_FLOOR_CENSOR"]=v
    sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(""),build("1"); ip=m0.initial_point(); rng=np.random.default_rng(0)
V=lambda m:[m.rvs_to_values[v] for v in m.free_RVs]
f0=m0.compile_fn(m0.logp(vars=[m0['obs']],sum=False)[0],inputs=V(m0),on_unused_input='ignore'); f1=m1.compile_fn(m1.logp(vars=[m1['obs']],sum=False)[0],inputs=V(m1),on_unused_input='ignore'); g1=m1.compile_dlogp()
from multiaxis_eci.models.mirt import raised_to_floor
o=m1["obs"].owner; a,b,n,k=[x for x in o.inputs if getattr(x,"ndim",0)==1 and x.type.dtype.startswith("float")][-4:]
import pytensor; ab=m1.compile_fn(m1.replace_rvs_by_values([a,b]),inputs=V(m1),on_unused_input='ignore')
n=np.asarray(n.eval()); k=np.asarray(k.eval())
for t in range(3):
    q={x:v+.3*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}; x0,x1=np.asarray(f0(q)),np.asarray(f1(q)); r=np.flatnonzero(x0!=x1); A,B=ab(q)
    ref=betabinom.logcdf(np.floor(k[r]+1e-9),n[r],A[r],B[r]); print("> rows changed",len(r),"max error vs scipy",np.abs(x1[r]-ref).max(),"others equal",(np.delete(x0,r)==np.delete(x1,r)).all(),"grad finite",np.isfinite(g1(q)).all(),"P(<=c) mean",np.exp(ref).mean().round(3))
