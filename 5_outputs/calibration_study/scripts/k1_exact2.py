"""Exact integrated LOO of a K=1 fit with or without a release x benchmark effect. The latent block of a release is its
level psi (1-D, two-stage grid) and its affinities a[benchmark] ~ N(0, tau^2) (Gauss-Hermite given psi, independent across
benchmarks), all integrated without the judged score; the rest reweighted by PSIS. One chain per call.
Usage: k1_exact.py TRACE KIND(base|affinity|relbench) CHAIN DRAWS OUT.npz   (cwd = calib worktree)"""
import sys,time,warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, xarray as xr, arviz as az
from scipy.special import logsumexp,expit
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.ppc import boundary_mask
from multiaxis_eci.models import mirt
tr,kind,ch,nd,out=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
f=il.load_fit(tr,[ch]); S0=f["S"]; ix=np.linspace(0,S0-1,min(nd,S0)).astype(int)
if len(sys.argv)>7: ix=ix[int(sys.argv[7])::4]
for k,v in list(f.items()):
    if isinstance(v,np.ndarray) and v.ndim>=2 and v.shape[0]==S0: f[k]=v[ix]
if f["skew"] is not None: f["skew"]=tuple(a[ix] for a in f["skew"])
f["S"]=S=len(ix); d=f["data"]; lin=f["lin"]; n=d.n_obs; b_all=d.bench_idx
post=xr.open_dataset(tr,group="posterior").isel(chain=ch); unit=np.full(n,-1); tau=np.zeros((S,n)); add=np.zeros((S,n))
if kind=="affinity":
    unit,nu=mirt.affinity_units(d,lin); tt=post["affinity_tau"].values[ix].astype(float); z=post["affinity_z"].values[ix]; tau=np.repeat(tt[:,None],n,1); add=tau*z[:,unit]
if kind=="relbench":
    g,ng=mirt.relbench_groups(d,lin); tt=post["relbench_tau"].values[ix].astype(float); z=post["relbench_z"].values[ix]; has=g>=0; tau=np.where(has,tt[:,None],0.); add=np.where(has,tau*z[:,np.where(has,g,0)],0.)
eta=np.einsum("sjk,sjk->sj",f["A"][:,b_all],f["theta"][:,d.model_idx])-f["D"][:,b_all]+add
cond=il.obs_loglik(eta,f["c"],f["phi"][:,b_all],f["n_items"],f["k"],f["y"],f["ceil"][:,b_all])
st=xr.open_dataset(tr,group="log_likelihood")["obs"].isel(chain=ch).values[ix]; gap=np.abs(cond-st).max(); assert gap<2e-2,gap
rng=np.random.default_rng([ch,int(sys.argv[7]) if len(sys.argv)>7 else 9]); LD=cond.copy(); ETA=eta.copy(); done=np.zeros(n,bool)
NZ=int(sys.argv[6]) if len(sys.argv)>6 else 61
def nodes_(k,r): x=np.linspace(-r,r,k); l=-.5*x*x; return x,l-np.log(np.exp(l).sum())
x5,lw5=nodes_(33,4.); xq,lwq=nodes_(NZ,5.)
H=.004
def table(eta0,lo,hi,args):
    '''ll of each (draw, score) on a uniform eta grid, read by linear interpolation'''
    k=int(np.ceil((hi-lo)/H))+2; gr=lo+H*np.arange(k); return gr[0],il.obs_loglik(gr[None,None,:],*[a[:,:,None] for a in args])
def read(tb,e):
    lo,L=tb; S_,J_=L.shape[:2]; u=(e-lo)/H; i=np.clip(u.astype(np.int32),0,L.shape[2]-2); w=u-i; s=np.arange(S_)[:,None,None,None]; j=np.arange(J_)[None,None,None,:]
    a=L[s,j,i]; return a+w*(L[s,j,i+1]-a)
def lse(a,ax): m=a.max(ax,keepdims=True); return (m+np.log(np.exp(a-m).sum(ax,keepdims=True))).squeeze(ax)
def tables(psi,o,A,off,D,args,tu,groups,nodes,lwn,tb):
    """psi (S,G): ll (S,G,Q,J), per-unit log L (S,G,U)"""
    e=A[:,None,None,:]*(psi[:,:,None,None]+off[:,None,None,:])-D[:,None,None,:]+tu[:,None,None,:]*nodes[None,None,:,None]
    ec=np.clip(e,-12,12); ll=read(tb,ec); T=np.stack([lse(ll[...,g].sum(-1)+lwn,2) for g in groups],-1); return e,ll,T
def logprior(psi,P0,h,skew):
    lp=-.5*P0[:,None]*psi**2+h[:,None]*psi
    return lp if skew is None else lp+il.skew_terms(psi[...,None],tuple(s[:,None,:] for s in skew))[0][...,0]
t0=time.time()
for blk in il.block_priors(f):
    o=blk["obs"]; b=b_all[o]; P0,h=blk["prior"][0][:,0,0],blk["prior"][1][:,0]; A=f["A"][:,b,0]; D=f["D"][:,b]; off=blk["off"][...,0]; tu=tau[:,o]
    args=tuple(np.broadcast_to(a,(S,len(o))) for a in (f["c"][o][None],f["phi"][:,b],f["n_items"][o][None],f["k"][o][None],f["y"][o][None],f["ceil"][:,b]))
    groups=[np.flatnonzero(b==q) for q in np.unique(b)]; ug=np.empty(len(o),int)
    for u,g in enumerate(groups): ug[g]=u
    flat=not tu.any(); n5,l5,nq,lq=(np.zeros(1),np.zeros(1),np.zeros(1),np.zeros(1)) if flat else (x5,lw5,xq,lwq)
    tb=table(None,-12.,12.,args)
    c=np.broadcast_to(np.linspace(-9,9,91),(S,91)); _,_,T=tables(c,o,A,off,D,args,tu,groups,n5,l5,tb); lp=logprior(c,P0,h,blk["skew"])
    tot=lp+T.sum(-1); cav=np.concatenate([tot[...,None],tot[...,None]-T],-1); ok=(cav>cav.max(1,keepdims=True)-14).any(-1)
    lo=np.array([c[0][r].min() for r in ok])-.2; hi=np.array([c[0][r].max() for r in ok])+.2
    G=61; psi=lo[:,None]+(hi-lo)[:,None]*np.linspace(0,1,G); lp=logprior(psi,P0,h,blk["skew"])
    e,ll,T=tables(psi,o,A,off,D,args,tu,groups,nq,lq,tb); tot=lp+T.sum(-1)                       # (S,G)
    for j in range(len(o)):
        g=groups[ug[j]]; rest=ll[...,g].sum(-1)-ll[...,j]+lq                                    # (S,G,Q) the unit without score j
        w=(tot-T[...,ug[j]])[:,:,None]+rest; w=w.reshape(S,-1); den=lse(w,1); LD[:,o[j]]=lse(w+ll[...,j].reshape(S,-1),1)-den
        cum=np.exp(w-den[:,None]).cumsum(1); pick=np.minimum((cum<rng.uniform(size=(S,1))*cum[:,-1:]).sum(1),w.shape[1]-1)
        gi,qi=np.divmod(pick,len(nq)); s=np.arange(S); jit=(rng.uniform(size=S)-.5)*(hi-lo)/(G-1)
        ETA[:,o[j]]=e[s,gi,qi,j]+A[:,j]*jit
    done[o]=True
c_,dd,phi=f["c"][None],f["ceil"][:,b_all],f["phi"][:,b_all]; mu=np.clip(c_+(dd-c_)*expit(ETA),1e-12,1-1e-12); y=rng.beta(mu*phi,(1-mu)*phi)
N=f["n_items"]; it=N>0; ni=np.maximum(np.rint(N[it]).astype(int),1); y[:,it]=rng.binomial(ni,y[:,it])/ni
obs=np.asarray(d.scores,float)[None]; below=(y<obs)|((y==obs)&(rng.uniform(size=y.shape)<.5))
nm=d.mlookup.sort_values("model_idx")["model"].to_numpy(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
np.savez(out,LD=LD.astype(np.float32),below=below,model=nm[d.model_idx].astype(str),benchmark=bn[b_all].astype(str),keep=~boundary_mask(d),done=done,sec=time.time()-t0)
print(kind,ch,"gap",round(float(gap),5),"done",done.all(),round(time.time()-t0),"s",flush=True)
