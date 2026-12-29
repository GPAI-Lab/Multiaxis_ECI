"""Calibration and LOO of the 8 D/A chains against the 49 ordinary ones, 40 evenly spaced draws per chain. da_loo.py DATEST_DIR FLAGSHIP_TRACE"""
import sys,io,contextlib,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import numpy as np
from pathlib import Path
from multiaxis_eci import integrated_pit as ip, ppc
D,TR=map(Path,sys.argv[1:3])
with contextlib.redirect_stdout(io.StringIO()): data=ip._il().fit_context(TR)["data"]
keep=~ppc.boundary_mask(data); K=[c for c in range(50) if c!=24]; g=ip.load(TR,data,K); S=g.log_dens.shape[0]//49
ld=[*g.log_dens.reshape(49,S,-1)[:,:,keep]]; bl=[*g.below.reshape(49,S,-1)[:,:,keep]]
for k in range(4):
    f=next((D/f"start{k}").glob("5_outputs/*/*/trace_*.nc")); h=ip.load(f,data); n=h.log_dens.shape[0]//2; i=np.linspace(0,n-1,S).astype(int)
    ld+=[*h.log_dens.reshape(2,n,-1)[:,i][:,:,keep]]; bl+=[*h.below.reshape(2,n,-1)[:,i][:,:,keep]]
ld,bl=np.array(ld),np.array(bl); print(ld.shape)
def el(x): w,_=ppc.loo_weights(x); return np.log((w*np.exp(x-x.max(0))).sum(0))+x.max(0)
def pit(ix): w,k=ppc.loo_weights(ld[ix].reshape(-1,ld.shape[-1])); return np.clip((w*bl[ix].reshape(-1,ld.shape[-1])).sum(0),0,1)
cov=lambda p,q:100*((p>(1-q)/2)&(p<1-(1-q)/2)).mean()
for n,ix in (("49 ordinary",np.arange(49)),("8 D/A",np.arange(49,57)),("4 from D",np.arange(49,53)),("4 from A",np.arange(53,57)),("all 57",np.arange(57))):
    p=pit(ix); print(f"PIT {n}: variance {p.var():.4f} mean {p.mean():.3f} cover 50/90/98 {cov(p,.5):.1f} {cov(p,.9):.1f} {cov(p,.98):.1f}")
rng=np.random.default_rng(0); v=[pit(rng.choice(49,8,False)).var() for _ in range(40)]; print(f"random 8 ordinary chains: variance {np.mean(v):.4f} range {min(v):.4f} {max(v):.4f}")
E=np.array([el(x) for x in ld]); t=E.sum(1); print(f"LOO per chain ({S} draws): ordinary mean {t[:49].mean():.0f} sd {t[:49].std():.0f} range {t[:49].min():.0f} {t[:49].max():.0f}; D/A chains",t[49:].round(0))
# pooled, 8 chains against random 8 ordinary ones
L=lambda ix: el(ld[ix].reshape(-1,ld.shape[-1])); a=L(np.arange(49,57)); R=np.array([L(rng.choice(49,8,False)).sum() for _ in range(60)])
d=a-L(np.arange(0,8)); print(f"pooled LOO, 8 D/A chains {a.sum():.0f}; random 8 ordinary: mean {R.mean():.0f} sd {R.std():.0f} range {R.min():.0f} {R.max():.0f}")
