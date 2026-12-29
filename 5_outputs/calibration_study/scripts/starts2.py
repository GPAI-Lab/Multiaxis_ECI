"""Log-density and stiffness of random starts (support point + U(-1,1) on every unconstrained value, nutpie's rule) under start rules."""
import sys,os,runpy,numpy as np
import nutpie
from pathlib import Path
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
from multiaxis_eci import config
config.RESULTS_DIR=Path(S+"alt2")
class Stop(Exception): pass
got={}
def grab(*a,**k): got["m"]=a[0]; raise Stop
nutpie.compile_pymc_model=grab
os.environ.update(MX_FLOOR_CENSOR="1",MX_NOISE_GAMMA="1",MX_NOISE_SHARE="gamma")
sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
try: runpy.run_path("3_fit/fit.py",run_name="__main__")
except Stop: pass
m=got["m"]; ip=m.initial_point(); lp,dl=m.compile_logp(),m.compile_dlogp(); rng=np.random.default_rng(1); names=list(ip); print("> support point: gamma",ip["noise_gamma_interval__"],"rho",ip["noise_rho_interval__"],"| free",[n for n in names if np.size(ip[n])<3])
G="noise_gamma_interval__"; R="noise_rho_interval__"; g=lambda x:np.array(np.log(x/(2-x)))
J={k:[rng.uniform(-1,1,np.shape(v)) for _ in range(100)] for k,v in ip.items()}
def ev(n,c,nojit=()):
    X=[{k:np.asarray(c.get(k,v))+(0 if k in nojit else J[k][i]) for k,v in ip.items()} for i in range(100)]; L=np.array([float(lp(x)) for x in X]); f=np.isfinite(L); Nn=np.array([np.abs(dl(x)).max() for x,o in zip(X,f) if o])
    print(f"> {n:34s} impossible {(~f).sum():2d} | logp median {np.median(L[f]):.3g} worst {L[f].min():.3g} below -5e5: {(L[f]<-5e5).sum():2d} | largest gradient median {np.median(Nn):.2g} worst {Nn.max():.2g}")
w=np.array(np.log(.15)); print("> sigma_b_mu support",np.exp(ip["sigma_b_mu"]).round(3))
ev("now",{}); ev("gamma .5",{G:g(.5)}); ev("sigma .15",{"sigma_b_mu":w}); ev("both",{G:g(.5),"sigma_b_mu":w}); ev("both, no jitter on them",{G:g(.5),"sigma_b_mu":w},(G,"sigma_b_mu"))
