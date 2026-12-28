"""Checks of MX_NOISE_SIZE=1: tau -> 0 gives back the shared-questions model; at any tau the units' log-probabilities equal the sum over the three sizes of
models whose sigma_b is moved by hand; gradient; random starts; 'none' one level further."""
import re
"""Checks of MX_ITEM_SHARE=1: kappa -> 0 gives back rho^gap; the graph equals an independent numpy filter and pmf; gradient against finite differences; random starts."""
import sys,os,runpy,time,numpy as np
import nutpie
from pathlib import Path
from scipy.special import expit,gammaln
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
from multiaxis_eci import config
config.RESULTS_DIR=Path(S+"alt3")
class Stop(BaseException): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
from multiaxis_eci.models import mirt
os.environ.update(MX_FLOOR_CENSOR="1",MX_NOISE_SHARE="effort"); os.environ.pop("MX_NOISE_GAMMA",None)
keep={}; ec=mirt.effort_chains
def ec2(data,lin): keep["d"]=data; keep["steps"]=ec(data,lin); return keep["steps"]
mirt.effort_chains=ec2; rf=mirt.raised_to_floor
def rf2(*a): keep["raised"]=rf(*a); return keep["raised"]
mirt.raised_to_floor=rf2

def build(size,none=""):
    os.environ.update(MX_ITEM_SHARE="1",MX_NOISE_SIZE=size,MX_NONE_FURTHER=none); sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
A=os.environ["PART"]; T00=time.time(); m0=build(""); s0=keep["steps"]; m1=build("1"); m2=build("1","1"); s2=keep["steps"]; d=keep["d"]
nm=d.mlookup.sort_values("model_idx")["model"].astype(str).to_numpy(); print("> gaps before/after moving 'none':",{float(a):int((np.concatenate([g for _,g in s0[1:]])==a).sum()) for a in np.unique(np.concatenate([g for _,g in s0[1:]]))},{float(a):int((np.concatenate([g for _,g in s2[1:]])==a).sum()) for a in np.unique(np.concatenate([g for _,g in s2[1:]]))})
from multiaxis_eci.models.mirt import affinity_units
import inspect
fr=[x for x in (0,)]; V=lambda m:[m.rvs_to_values[v].name for v in m.free_RVs]
ob0,ob1=m0.compile_logp(m0["obs"],sum=False),m1.compile_logp(m1["obs"],sum=False); lp,g=m1.compile_logp(),m1.compile_dlogp(); ip=m1.initial_point(); kt=[k for k in ip if "noise_tau" in k][0]; print("> parameters added",[k for k in ip if k not in m0.initial_point()]); rng=np.random.default_rng(1)
# units, rebuilt from the names alone
from multiaxis_eci.models import mirt as M
L={}; oa=M.affinity_units
import pandas as pd
def units():
    import gc
    return None
um=mirt.affinity_units; cap={}
mirt.affinity_units=lambda *a:cap.setdefault("u",um(*a)); build("1"); unit,nu=cap["u"]
sbz=[k for k in ip if "sigma_b_mu" in k][0]
print('> built',round(time.time()-T00),'s',flush=True)
for t in range(3) if 'sum' in A else ():
    q={x:v+.2*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}; q0={k:v for k,v in q.items() if k in V(m0)}; q[kt]=np.array(-18.); a=np.bincount(unit,np.asarray(ob0(q0)).ravel(),nu); b=np.bincount(unit,np.asarray(ob1(q)).ravel(),nu); print("> tau~0: worst gap per release x benchmark",np.abs(a-b).max())
    for tau in (.2,.4):
        q[kt]=np.array(np.log(tau)); T=[]
        for x,w in ((0,2/3),(-3**.5,1/6),(3**.5,1/6)):
            # sigma_b = floor + exp(mu + ...): move the non-floor part so that the whole sigma_b is multiplied by the factor
            f_=np.exp(x*tau-tau**2); z=[k for k in ip if "sigma_b_z" in k][0]; lt=[k for k in ip if "sigma_b_tau" in k][0]; mu_=q0[sbz]; ts=np.exp(q0[lt]); s=np.exp(mu_+ts*q0[z]); s2_=(s+.005)*f_-.005
            if (s2_<=0).any(): T=None; break
            qq={**q0,z:(np.log(s2_)-mu_)/ts}; T.append(np.log(w)+np.bincount(unit,np.asarray(ob0(qq)).ravel(),nu))
        if T is None: print(">  tau",tau,"not comparable here"); continue
        T=np.array(T); c=np.logaddexp.reduce(T); b=np.bincount(unit,np.asarray(ob1(q)).ravel(),nu); print(">  tau",tau,"worst gap with the sum over the three sizes",np.abs(b-c).max(),"units",nu)
    q[kt]=np.array(np.log(.35)); gr=g(q); names=V(m1); off=np.r_[0,np.cumsum([np.size(q[n]) for n in names])]
    if t==1:
        e=1e-5; w=[]
        for n in names:
            u=rng.standard_normal(np.shape(q[n])); a={**q,n:q[n]+e*u}; b={**q,n:q[n]-e*u}; fd=(float(lp(a))-float(lp(b)))/(2*e); an=float((gr[off[names.index(n)]:off[names.index(n)+1]]*np.ravel(u)).sum()); w.append((abs(fd-an)/(1+abs(an)),n,round(an,2)))
        print(">  gradient: worst relative gap",[(f"{x[0]:.1e}",x[1],x[2]) for x in sorted(w)[-3:]])
for n,m in (("shared questions",m0),("+ size, none further",m2)) if "starts" in A else ():
    G=m.compile_dlogp(); f=m.compile_logp(); p=m.initial_point(); t0=time.time(); [G(p) for _ in range(60)]; ms=(time.time()-t0)/60*1e3; X=[{k:v+rng.uniform(-1,1,np.shape(v)) for k,v in p.items()} for _ in range(40)]; L=np.array([float(f(x)) for x in X]); ok=np.isfinite(L); H=np.array([np.abs(G(x)).max() for x,o in zip(X,ok) if o]); print(f"> {n}: gradient {ms:.2f} ms | random starts impossible {(~ok).sum()} logp median {np.median(L[ok]):.3g} worst {L[ok].min():.3g} largest gradient {np.median(H):.2g} / {H.max():.2g}")
