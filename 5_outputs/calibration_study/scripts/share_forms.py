"""Forms of the noise shared by the effort variants of a release on a benchmark, compared on the draws of an EXISTING trace.
The release's own ability block is integrated again under each form (importance sampling, common random numbers); only the
shared parameters (loadings, difficulties, sigma_b, gamma, offsets) are kept from the trace. The own noise of a group is
u ~ N(0, R), propagated from score to score (Kalman), each score keeping its Beta-binomial. Score i is always predicted last,
given the other variants. Usage: share_forms.py TRACE CHAIN DRAWS OUT.npz [WORKERS]   (cwd = repo of the trace)"""
import os,sys,time,warnings; warnings.filterwarnings("ignore"); os.environ["VECLIB_MAXIMUM_THREADS"]="1"
import re,multiprocessing as mp; from pathlib import Path
import numpy as np, xarray as xr
from scipy.special import expit,gammaln,logsumexp,betainc
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.ppc import boundary_mask
MIN4=4e-4
try: from multiaxis_eci.models.mirt import GAMMA_MIN_4V as MIN4
except ImportError: pass
tr,ch,nd,out=Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; NW=int(sys.argv[5]) if len(sys.argv)>5 else 8; M,INF=int(os.environ.get("ISM",256)),2.
f=il.load_fit(tr,[ch]); S0=f["S"]; ix=np.linspace(0,S0-1,min(2*nd,S0)).astype(int)[::2]
for k,v in list(f.items()):
    if isinstance(v,np.ndarray) and v.ndim>=2 and v.shape[0]==S0: f[k]=v[ix]
if f["skew"] is not None: f["skew"]=tuple(a[ix] for a in f["skew"])
f["S"]=S=len(ix); d,lin=f["data"],f["lin"]; n=d.n_obs; b_all=d.bench_idx; post=xr.open_dataset(tr,group="posterior").isel(chain=ch)
gam=post["noise_gamma"].values[ix].astype(float) if "noise_gamma" in post else np.full(S,.5); sig=post["sigma_b"].values[ix].astype(float)[:,b_all]
N=f["n_items"]; y=np.where(N>0,np.divide(f["k"],np.where(N>0,N,1)),f["y"]); C=f["c"]; dd=f["ceil"][:,b_all]
cens=np.asarray(f.get("cens",np.zeros(n,bool))).copy()
if "floorcens" in str(tr):
    from multiaxis_eci.models import mirt; cens[:]=False; cens[mirt.raised_to_floor(d,np.bincount(b_all,C)/np.bincount(b_all))]=True
kk=np.where(N>0,f["k"],0.); CST=np.where(N>0,gammaln(N+1)-gammaln(kk+1)-gammaln(N-kk+1),-np.log(f["y"])-np.log1p(-f["y"]))
names=d.mlookup.sort_values("model_idx")["model"].astype(str).to_numpy(); bn=d.blookup.sort_values("benchmark_idx")["benchmark"].astype(str).to_numpy()
def position(m):
    s=m.rsplit("_",1)[-1].lower() if "_" in m else ""
    if s in ("none","chat") or m.endswith("-instant"): return 0.
    if s in ("minimal","low","medium","high","xhigh","max"): return dict(minimal=.5,low=1,medium=2,high=3,xhigh=4,max=5)[s]
    q=re.fullmatch(r"(\d+)k",s); return 1+np.log2(int(q[1]))/2 if q else np.nan        # 1K = low, 16K = high, 64K = xhigh
pos=np.array([position(m) for m in names])[d.model_idx]
rel=np.arange(d.n_models)
if lin is not None: rel[np.asarray(lin.row_idx)]=d.n_models+np.asarray(lin.node_idx)
rel=rel[d.model_idx]
def corr(form,rho,p):
    k=len(p); R=np.eye(k); un=np.isnan(p)
    for i in range(k):
        for j in range(i):
            if form=="flat": r=rho
            elif form=="near": r=0.
            else:
                far=0. if form=="ar" else rho**3; r=far if un[i] or un[j] else rho**max(abs(p[i]-p[j]),.5)
            R[i,j]=R[j,i]=r
    if form=="near":
        o=[i for i in np.argsort(p) if not un[i]]
        for a,b in zip(o[:-1],o[1:]): R[a,b]=R[b,a]=rho
    w=np.linalg.eigvalsh(R)[0]
    if w<.02: e=(.02-w)/(1-w); R=(1-e)*R+e*np.eye(k)
    return R
FORMS=[("none",0.)]+[(a,r) for a in ("flat","ar","ar3") for r in (.3,.5,.7,.8,.9)]+[("near",.3),("near",.5)]
def ll(mu,ophi,j):
    """log p(score j | mean mu, 1 + phi); arrays"""
    phi=np.maximum(ophi-1,1e-3); a,b=mu*phi,(1-mu)*phi
    if cens[j]: v=1/(1+phi); t=np.maximum(1/(v+(1-v)/N[j])-1,1e-3); return np.log(np.maximum(betainc(mu*t,(1-mu)*t,min((np.floor(C[j]*N[j]+1e-9)+.5)/N[j],1.)),1e-300))
    g=gammaln(phi)-gammaln(a)-gammaln(b)
    if N[j]>0: return CST[j]+g+gammaln(kk[j]+a)+gammaln(N[j]-kk[j]+b)-gammaln(N[j]+phi)
    return CST[j]+g+a*np.log(f["y"][j])+b*np.log1p(-f["y"][j])
def mean(eta,j,s): return np.clip(C[j]+(dd[s,j][:,None]-C[j])*expit(eta),1e-9,1-1e-9)
def sd2(mu,j,s): return (sig[s,j][:,None]*np.maximum(4*mu*(1-mu),MIN4)**gam[s][:,None])**2
def lone(eta,j,s): mu=mean(eta,j,s); return ll(mu,mu*(1-mu)/sd2(mu,j,s),j)
def chain_ll(mus,js,order,R,s):
    """sequential log density of the scores of a group in `order`; also mean and 1+phi of the last one"""
    k=len(js); sh=mus[0].shape; m=np.zeros(sh+(k,)); P=np.broadcast_to(R,sh+(k,k)).copy(); L=[]
    for q,t in enumerate(order):
        j,mu0=js[t],mus[t]; v0=mu0*(1-mu0); mu=mu0
        if q: mu=np.clip(expit(np.log(mu0)-np.log1p(-mu0)+np.clip(np.sqrt(sd2(mu0,j,s))/v0*m[...,t],-30,30)),1e-9,1-1e-9)
        s2=sd2(mu,j,s); pt=np.maximum(P[...,t,t],1e-4); v=mu*(1-mu); op=v/(s2*pt); L.append(ll(mu,op,j))
        if q<len(order)-1:
            own=np.minimum(s2*pt,v); var=own+((v-own)/N[j] if N[j]>0 else 0.); col=P[...,:,t].copy(); g=col*(np.sqrt(s2)/var)[...,None]
            m+=g*(y[j]-mu)[...,None]; P-=(g*np.sqrt(s2)[...,None])[...,:,None]*col[...,None,:]
    return L,mu,op
Z=np.random.default_rng(20261222).standard_t(5,size=(M,8))
def block(args):
    bi,o,x0,off,P0,h,skew=args; K=x0.shape[1]; A=f["A"][:,b_all[o]]; D=f["D"][:,b_all[o]]; J=len(o); al=np.arange(S); rng=np.random.default_rng([7,ch,bi])
    off_=np.einsum("sjk,sjk->sj",A,off)-D; F=lambda e:np.stack([lone(e[:,[q]],o[q],al)[:,0] for q in range(J)],1)
    x=x0.copy(); H=1e-3
    for it in range(12):
        e=np.einsum("sjk,sk->sj",A,x)+off_; a,p_,m_=F(e),F(e+H),F(e-H); g1=(p_-m_)/(2*H); w=np.maximum(-(p_-2*a+m_)/H**2,1e-8)
        gr=np.einsum("sj,sjk->sk",g1,A)+h-np.einsum("skl,sl->sk",P0,x); P=np.einsum("sj,sjk,sjl->skl",w,A,A)+P0
        if skew is not None: _,u1,u2=il.skew_terms(x,skew); gr=gr+u1; P=P+np.maximum(-u2,1e-8)[:,:,None]*np.eye(K)
        st=np.clip(np.linalg.solve(P,gr[...,None])[...,0],-1,1); x=x+st
        if np.abs(st).max()<1e-5: break
    Ls=np.linalg.cholesky(np.linalg.inv(P)*INF**2+1e-10*np.eye(K)); z=Z[:,:K]; xs=x[:,None]+np.einsum("mk,slk->sml",z,Ls)
    lp=-.5*np.einsum("smk,skl,sml->sm",xs,P0,xs)+np.einsum("smk,sk->sm",xs,h)+3*np.log1p(z**2/5).sum(-1)[None]
    if skew is not None: lp=lp+il.skew_terms(xs,tuple(q[:,None,:] for q in skew))[0].sum(-1)
    eta=np.einsum("smk,sjk->smj",xs,A)+off_[:,None,:]; L1=np.stack([lone(eta[...,q],o[q],al) for q in range(J)],-1)
    grp=[np.flatnonzero(b_all[o]==b) for b in np.unique(b_all[o])]; multi=[g for g in grp if len(g)>1]; res={}; U=rng.uniform(size=(3,S,J))
    base=lp+sum(L1[...,g[0]] for g in grp if len(g)==1) if any(len(g)==1 for g in grp) else lp
    mus={q:mean(eta[...,q],o[q],al) for q in range(J)}
    def draw(q,W,mu,op):
        c=np.exp(W-W.max(1,keepdims=True)).cumsum(1); i=np.minimum((c<U[0][:,[q]]*c[:,-1:]).sum(1),M-1); r=np.random.default_rng([bi,q,ch]); a=mu[al,i]; ph=np.maximum(op[al,i]-1,1e-3); v=r.beta(np.maximum(a*ph,1e-9),np.maximum((1-a)*ph,1e-9))
        j=o[q]
        if N[j]>0: ni=max(int(round(N[j])),1); v=r.binomial(ni,v)/ni
        ob=float(d.scores[j]); return v<=ob+1e-9 if cens[j] else (v<ob)|((v==ob)&(U[1][:,q]<.5))
    for form,rho in FORMS:
        if form!="none" and not multi: res[form,rho]=None; continue
        tot=base.copy(); GL={}; pr={}
        for gi,g in enumerate(multi):
            js=[o[q] for q in g]; ms=[mus[q] for q in g]
            if form=="none": GL[gi]=sum(L1[...,q] for q in g)
            else:
                R=corr(form,rho,pos[js]); od=list(np.argsort(np.where(np.isnan(pos[js]),99,pos[js]),kind="stable")); GL[gi]=sum(chain_ll(ms,js,od,R,al)[0])
                for t,q in enumerate(g): L,mu,op=chain_ll(ms,js,[r for r in od if r!=t]+[t],R,al); pr[q]=(sum(L[:-1]),L[-1],mu,op)
            tot=tot+GL[gi]
        ld=np.empty((S,J)); be=np.empty((S,J),bool); wn=np.exp(tot-logsumexp(tot,1)[:,None]); ess=1/(wn**2).sum(1)
        for g in grp:
            for q in g:
                if q in pr: W=tot-GL[[i for i,x_ in enumerate(multi) if q in x_][0]]+pr[q][0]; l=pr[q][1]; mu,op=pr[q][2:]
                else: W=tot-L1[...,q]; l=L1[...,q]; mu=mus[q]; op=mu*(1-mu)/sd2(mu,o[q],al)
                ld[:,q]=logsumexp(W+l,1)-logsumexp(W,1); be[:,q]=draw(q,W,mu,op)
        res[form,rho]=(ld,be,np.median(ess))
    return o,res
if __name__=="__main__":
    t0=time.time(); jobs=[(i,b["obs"],b["x0"],b["off"],*b["prior"],b["skew"]) for i,b in enumerate(il.block_priors(f))]; jobs.sort(key=lambda j:-len(j[1]))
    LD=np.full((len(FORMS),S,n),np.nan,np.float32); BE=np.zeros((len(FORMS),S,n),bool); ES=[]
    with mp.get_context("fork").Pool(NW) as pool:
        for o,res in pool.imap_unordered(block,jobs,chunksize=1):
            for i,k in enumerate(FORMS):
                r=res[k] if res[k] is not None else res["none",0.]; LD[i][:,o]=r[0]; BE[i][:,o]=r[1]; ES.append((i,r[2]))
    e=np.array(ES); print("nan",int(np.isnan(LD).sum()),"ESS of",M,"(5%, 50%) by form",{f"{FORMS[i][0]}{FORMS[i][1]}":np.quantile(e[e[:,0]==i,1],[.05,.5]).round(0).tolist() for i in (0,3,8,13)},round(time.time()-t0),"s",flush=True)
    np.savez(out,LD=LD,below=np.packbits(BE,axis=-1),forms=np.array([f"{a}:{r}" for a,r in FORMS]),model=names[d.model_idx],benchmark=bn[b_all],rel=rel,pos=pos,keep=~boundary_mask(d),cens=cens,n=n)
