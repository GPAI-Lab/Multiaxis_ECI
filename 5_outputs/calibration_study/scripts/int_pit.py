"""Integrated LOO-PIT, one chain: the release's level (or the unchained model's theta) is drawn from its
cavity (all scores of the block but the judged one), the rest reweighted by PSIS on the integrated
density. Beside it, on the same draws: the PSIS LOO-PIT and the in-sample PIT.
Usage: int_pit.py WORKTREE TRACE CHAIN THIN OUT.npz"""
import sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, arviz as az
from scipy.special import expit, logsumexp
wt,tr,ch,thin,out=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
sys.path.insert(0,str(wt/"4_diagnostics")); import integrated_loo as il
f=il.load_fit(tr,[ch]); S0=f["S"]; ix=np.arange(0,S0,thin)
for k,v in list(f.items()):
    if isinstance(v,np.ndarray) and v.ndim>=2 and v.shape[0]==S0: f[k]=v[ix]
if f["skew"] is not None: f["skew"]=tuple(a[ix] for a in f["skew"])
f["S"]=S=len(ix); d=f["data"]; cond=il.conditional_loglik(f); integ=cond.copy()
rng=np.random.default_rng(ch); n=d.n_obs; eta_c=np.einsum("sjk,sjk->sj",f["A"][:,d.bench_idx],f["theta"][:,d.model_idx])-f["D"][:,d.bench_idx]
eta_i=eta_c.copy(); eye=np.eye(f["A"].shape[2]); nb=0
for blk in il.block_priors(f):
    o,off,skew=blk["obs"],blk["off"],blk["skew"]; b=d.bench_idx[o]; P0,h=blk["prior"]; A=f["A"][:,b]; D=f["D"][:,b]
    args=tuple(np.broadcast_to(a,(S,len(o))) for a in (f["c"][o][None],f["phi"][:,b],f["n_items"][o][None],f["k"][o][None],f["y"][o][None],f["ceil"][:,b]))
    x=blk["x0"].copy(); offe=np.einsum("sjk,sjk->sj",A,off)-D
    for it in range(12):
        eta=np.einsum("sjk,sk->sj",A,x)+offe; _,d1,d2=il.eta_derivatives(eta,args); w=np.maximum(-d2,1e-8)
        g=np.einsum("sj,sjk->sk",d1,A)+h-np.einsum("skl,sl->sk",P0,x); pp=P0
        if skew is not None:
            _,g1,g2=il.skew_terms(x,skew); g=g+g1; pp=P0+np.maximum(-g2,1e-8)[:,:,None]*eye
        P=np.einsum("sj,sjk,sjl->skl",w,A,A)+pp
        if it==11: break
        x=x+np.clip(np.linalg.solve(P,g[...,None])[...,0],-1,1)
    v=np.einsum("sjk,skl,sjl->sj",A,np.linalg.inv(P),A); den=1-w*v; ok=den>1e-3; vc=np.where(ok,v/np.where(ok,den,1),np.nan); mc=eta-d1*vc
    nodes=mc[...,None]+np.sqrt(vc)[...,None]*il.GH_X; ll=logsumexp(il.obs_loglik(nodes,*[a[...,None] for a in args])+il.LOG_GH_W,axis=-1)
    good=np.isfinite(ll)&np.isfinite(vc); nb+=int((~good).sum())
    integ[:,o]=np.where(good,ll,cond[:,o]); eta_i[:,o]=np.where(good,mc+np.sqrt(np.where(good,vc,0))*rng.standard_normal(mc.shape),eta_c[:,o])
def draw(eta):
    c,dd,phi=f["c"][None],f["ceil"][:,d.bench_idx],f["phi"][:,d.bench_idx]; mu=np.clip(c+(dd-c)*expit(eta),1e-12,1-1e-12)
    y=rng.beta(np.maximum(mu*phi,1e-9),np.maximum((1-mu)*phi,1e-9)); N=f["n_items"]; it=N>0; ni=np.maximum(np.rint(N[it]).astype(int),1); y[:,it]=rng.binomial(ni,y[:,it])/ni; return y
obs=np.asarray(d.scores,float)[None]; tie=rng.uniform(size=(S,n))
def pit(y,w): return (w*((y<obs)+tie*(y==obs))).sum(0)
def psis(l):
    lw,k=az.psislw(-l.T); return np.exp(np.asarray(lw).T),np.asarray(k)
yc,yi=draw(eta_c),draw(eta_i); wc,kc=psis(cond); wi,ki=psis(integ)
from multiaxis_eci.ppc import boundary_mask
nm=d.mlookup.sort_values("model_idx")["model"].to_numpy(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
np.savez(out,model=nm[d.model_idx].astype(str),benchmark=bn[d.bench_idx].astype(str),keep=~boundary_mask(d),pin=pit(yc,1/S),ppsis=pit(yc,wc),pint=pit(yi,wi),kc=kc,ki=ki,ec=logsumexp(np.log(wc)+cond,axis=0),ei=logsumexp(np.log(wi)+integ,axis=0),bad=nb)
