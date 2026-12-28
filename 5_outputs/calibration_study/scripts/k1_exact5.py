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
ARC=kind=="arcshare"
GAM=None; SH=kind=="floorcens_gammashare"
def lgt(e,c,dd): m=np.clip(c+(dd-c)*expit(e),1e-9,1-1e-9); return np.log(m)-np.log1p(-m)
def amp(l): m=expit(l); return np.maximum(4*m*(1-m),mirt.GAMMA_MIN_4V)**(GAM.reshape((-1,)+(1,)*(np.ndim(l)-1))-1)
PHI=f["phi"][:,b_all]
if "gamma" in kind:
    GAM=post["noise_gamma"].values[ix].astype(float); _ll=il.obs_loglik
    def phi_mu(mu,phi): return (1+phi)*np.maximum(4*mu*(1-mu),mirt.GAMMA_MIN_4V)**(1-2*GAM.reshape((-1,)+(1,)*(np.ndim(mu)-1)))-1
    def _llg(eta,c,phi,n_,k,y,d=1.):
        mu=c+(d-c)*expit(eta); mu=np.broadcast_to(mu,np.broadcast_shapes(np.shape(mu),np.shape(phi))); return _ll(eta,c,phi_mu(mu,phi),n_,k,y,d)
    il.obs_loglik=_llg
if kind in ("noiseshare","arcshare"):
    unit,nu=mirt.affinity_units(d,lin); rho=post["noise_rho"].values[ix].astype(float); sb=post["sigma_b"].values[ix].astype(float); z=post["affinity_z"].values[ix]; tau=(1 if ARC else 4)*np.sqrt(rho)[:,None]*sb[:,b_all]; add=tau*z[:,unit]
if kind=="relbench":
    g,ng=mirt.relbench_groups(d,lin); tt=post["relbench_tau"].values[ix].astype(float); z=post["relbench_z"].values[ix]; has=g>=0; tau=np.where(has,tt[:,None],0.); add=np.where(has,tau*z[:,np.where(has,g,0)],0.)
if SH:
    g,ng=mirt.relbench_groups(d,lin); has=g>=0; rho=post["noise_rho"].values[ix].astype(float); sb=post["sigma_b"].values[ix].astype(float); z=post["affinity_z"].values[ix]
    tau=np.where(has,4*np.sqrt(rho)[:,None]*sb[:,b_all],0.); add=np.where(has,tau*z[:,np.where(has,g,0)],0.); PHI=1/(4*np.where(has,1-rho[:,None],1.)*sb[:,b_all]**2)-1
CENS=kind.startswith("floorcens"); rows=mirt.raised_to_floor(d,np.bincount(b_all,f["c"])/np.bincount(b_all)); isr=np.zeros(n,bool); isr[rows]=True
def cdf_floor(eta,c,phi,n_,d_):
    if SH: d_=np.ones_like(d_)
    """log P(k <= c N) of one score, eta (S,...) and phi, d_ (S,)"""
    sh=(-1,)+(1,)*(eta.ndim-1); k=np.arange(int(np.floor(c*n_+1e-9))+1.); l=il.obs_loglik(eta[...,None],0. if SH else c,phi.reshape(sh+(1,)),n_,k,.5,d_.reshape(sh+(1,))); return logsumexp(l,axis=-1)
eta=np.einsum("sjk,sjk->sj",f["A"][:,b_all],f["theta"][:,d.model_idx])-f["D"][:,b_all]+(0 if ARC or SH else add)
EPS=1e-9
def angle(e,c,dd): m=np.clip(c+(dd-c)*expit(e),EPS,1-EPS); return np.arctan2(np.sqrt(m),np.sqrt(1-m))
def mean_(a): return EPS+(1-2*EPS)*np.sin(a)**2
def ll_angle(a,phi,n_,k_,y_): m=mean_(a); return il.obs_loglik(np.log(m)-np.log1p(-m),0.,phi,n_,k_,y_,1.)
if ARC:
    eta=angle(eta,f["c"][None],f["ceil"][:,b_all])+add; cond=ll_angle(eta,f["phi"][:,b_all],f["n_items"],f["k"],f["y"])
elif SH:
    eta=lgt(eta,f["c"][None],f["ceil"][:,b_all]); eta=eta+add*amp(eta); cond=il.obs_loglik(eta,0.,PHI,f["n_items"],f["k"],f["y"],1.)
else: cond=il.obs_loglik(eta,f["c"],f["phi"][:,b_all],f["n_items"],f["k"],f["y"],f["ceil"][:,b_all])
if CENS:
    for j in rows: cond[:,j]=cdf_floor(eta[:,j],f["c"][j],PHI[:,j],f["n_items"][j],f["ceil"][:,b_all[j]])
st=xr.open_dataset(tr,group="log_likelihood")["obs"].isel(chain=ch).values[ix]; gap=np.abs(cond-st).max(); assert gap<2e-2,gap
rng=np.random.default_rng([ch,int(sys.argv[7]) if len(sys.argv)>7 else 9]); LD=cond.copy(); ETA=eta.copy(); done=np.zeros(n,bool)
NZ=int(sys.argv[6]) if len(sys.argv)>6 else 61
def nodes_(k,r): x=np.linspace(-r,r,k); l=-.5*x*x; return x,l-np.log(np.exp(l).sum())
x5,lw5=nodes_(33,4.); xq,lwq=nodes_(NZ,5.)
H=.004
def table(eta0,lo,hi,args):
    '''ll of each (draw, score) on a uniform eta grid, read by linear interpolation'''
    if ARC:
        k=1602; gr=np.linspace(0,np.pi/2,k); c_,ph_,n_,k_,y_,d_=[a[:,:,None] for a in args]; return None,ll_angle(gr[None,None,:],ph_,n_,k_,y_)
    k=int(np.ceil((hi-lo)/H))+2; gr=lo+H*np.arange(k); q=[a[:,:,None] for a in args]
    if SH: q[0],q[5]=0.,1.
    return gr[0],il.obs_loglik(gr[None,None,:],*q)
def read(tb,e):
    lo,L=tb; S_,J_=L.shape[:2]
    if ARC: e=np.abs(e); e=np.where(e>np.pi/2,np.pi-e,e); u=e/(np.pi/2)*(L.shape[2]-1)
    else: u=(e-lo)/H
    i=np.clip(u.astype(np.int32),0,L.shape[2]-2); w=u-i; s=np.arange(S_)[:,None,None,None]; j=np.arange(J_)[None,None,None,:]
    a=L[s,j,i]; return a+w*(L[s,j,i+1]-a)
def lse(a,ax): m=a.max(ax,keepdims=True); return (m+np.log(np.exp(a-m).sum(ax,keepdims=True))).squeeze(ax)
def tables(psi,o,A,off,D,args,tu,groups,nodes,lwn,tb):
    """psi (S,G): ll (S,G,Q,J), per-unit log L (S,G,U)"""
    e=A[:,None,None,:]*(psi[:,:,None,None]+off[:,None,None,:])-D[:,None,None,:]
    if ARC: e=angle(e,args[0][:,None,None,:],args[5][:,None,None,:])
    if SH: e=lgt(e,args[0][:,None,None,:],args[5][:,None,None,:]); e=e+tu[:,None,None,:]*amp(e)*nodes[None,None,:,None]
    else: e=e+tu[:,None,None,:]*nodes[None,None,:,None]
    ec=e if ARC else np.clip(e,-12,12); ll=read(tb,ec); T=np.stack([lse(ll[...,g].sum(-1)+lwn,2) for g in groups],-1); return e,ll,T
def logprior(psi,P0,h,skew):
    lp=-.5*P0[:,None]*psi**2+h[:,None]*psi
    return lp if skew is None else lp+il.skew_terms(psi[...,None],tuple(s[:,None,:] for s in skew))[0][...,0]
t0=time.time()
for blk in il.block_priors(f):
    o=blk["obs"]; b=b_all[o]; P0,h=blk["prior"][0][:,0,0],blk["prior"][1][:,0]; A=f["A"][:,b,0]; D=f["D"][:,b]; off=blk["off"][...,0]; tu=tau[:,o]
    args=tuple(np.broadcast_to(a,(S,len(o))) for a in (f["c"][o][None],PHI[:,o],f["n_items"][o][None],f["k"][o][None],f["y"][o][None],f["ceil"][:,b]))
    groups=[np.flatnonzero(b==q) for q in np.unique(b)]; ug=np.empty(len(o),int)
    for u,g in enumerate(groups): ug[g]=u
    flat=not tu.any(); n5,l5,nq,lq=(np.zeros(1),np.zeros(1),np.zeros(1),np.zeros(1)) if flat else (x5,lw5,xq,lwq)
    tb=table(None,-12.,12.,args)
    if CENS:
        for j in np.flatnonzero(isr[o]):
            gr=tb[0]+H*np.arange(tb[1].shape[2]); q=np.r_[gr[:-1:4],gr[-1]]; v=cdf_floor(np.broadcast_to(q,(S,len(q))),f["c"][o[j]],PHI[:,o[j]],f["n_items"][o[j]],f["ceil"][:,b[j]])
            tb[1][:,j]=np.stack([np.interp(gr,q,x) for x in v])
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
        if ARC: ETA[:,o[j]]=angle(A[:,j]*(psi[s,gi]+jit+off[:,j])-D[:,j],args[0][:,j],args[5][:,j])+tu[:,j]*nq[qi]
        elif SH: l=lgt(A[:,j]*(psi[s,gi]+jit+off[:,j])-D[:,j],args[0][:,j],args[5][:,j]); ETA[:,o[j]]=l+tu[:,j]*amp(l)*nq[qi]
        else: ETA[:,o[j]]=e[s,gi,qi,j]+A[:,j]*jit
    done[o]=True
c_,dd,phi=f["c"][None],f["ceil"][:,b_all],PHI; mu=mean_(ETA) if ARC else np.clip(expit(ETA),1e-12,1-1e-12) if SH else np.clip(c_+(dd-c_)*expit(ETA),1e-12,1-1e-12); phi=phi if GAM is None else phi_mu(mu,phi); y=rng.beta(mu*phi,(1-mu)*phi)
N=f["n_items"]; it=N>0; ni=np.maximum(np.rint(N[it]).astype(int),1); y[:,it]=rng.binomial(ni,y[:,it])/ni
obs=np.asarray(d.scores,float)[None]; below=(y<obs)|((y==obs)&(rng.uniform(size=y.shape)<.5))
usc=np.random.default_rng(2026).uniform(size=n)
if CENS: below[:,rows]=y[:,rows]<=obs[:,rows]+1e-9
nm=d.mlookup.sort_values("model_idx")["model"].to_numpy(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
np.savez(out,LD=LD.astype(np.float32),mu=mu.astype(np.float32),y=np.asarray(d.scores,float),n_items=f['n_items'],c=f['c'],sigma_b=post['sigma_b'].values[ix],below=below,raised=isr,usc=usc,model=nm[d.model_idx].astype(str),benchmark=bn[b_all].astype(str),keep=~boundary_mask(d),done=done,sec=time.time()-t0)
print(kind,ch,"gap",round(float(gap),5),"done",done.all(),round(time.time()-t0),"s",flush=True)
