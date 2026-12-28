import sys,os,runpy,numpy as np
import nutpie
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
os.environ["MX_FLOOR_CENSOR"]="1"
def build(v):
    os.environ["MX_NOISE_GAMMA"]=v
    sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(""),build("1"); V=lambda m:[m.rvs_to_values[v] for v in m.free_RVs]
L=lambda m:m.compile_fn(m.logp(vars=[m["obs"]],sum=False)[0],inputs=V(m),on_unused_input="ignore")
f0,f1,lp1,g1=L(m0),L(m1),m1.compile_logp(),m1.compile_dlogp(); ip=m1.initial_point(); rng=np.random.default_rng(0)
key=[k for k in ip if "noise_gamma" in k][0]; print("> key",key,"n free",len(ip),len(m0.initial_point()))
logit=lambda g:np.log(g/(2-g))
o=m1["obs"].owner; a,b=[x for x in o.inputs if getattr(x,"ndim",0)==1 and x.type.dtype.startswith("float")][-4:][:2]
ab=m1.compile_fn(m1.replace_rvs_by_values([a,b]),inputs=V(m1),on_unused_input="ignore")
for t in range(3):
    q={x:v+.3*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}
    q[key]=np.array(logit(.5)); q0={k:v for k,v in q.items() if k!=key}
    print("> gamma=.5 max diff",np.abs(np.asarray(f0(q0))-np.asarray(f1(q))).max())
    for g in (.3,.8,1.,1.5):
        q[key]=np.array(logit(g)); A,B=ab(q); print(">  gamma",g,"logp",float(np.round(lp1(q),1)),"grad finite",np.isfinite(g1(q)).all(),"phi max",(A+B).max().round(0))
q[key]=np.array(logit(1.)); A,B=ab(q); mu=A/(A+B); sd=np.sqrt(mu*(1-mu)/(1+A+B)); r=sd/(4*mu*(1-mu)); q[key]=np.array(logit(.5)); A0,B0=ab(q); r0=np.sqrt(mu*(1-mu)/(1+A0+B0))/np.sqrt(4*mu*(1-mu)); ok=4*mu*(1-mu)>4e-4; print("> sigma_b recovered at gamma 1 vs .5, max rel gap",np.abs(r/r0-1)[ok].max())
