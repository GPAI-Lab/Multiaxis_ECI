"""Alternatives for the noise (one global parameter each), compared on the draws of an EXISTING trace; built on share_forms.py.
The release's own ability block is integrated again under each form (importance sampling, common random numbers); only the
shared parameters (loadings, difficulties, sigma_b, gamma, offsets) are kept from the trace. The own noise of a group is
u ~ N(0, R), propagated from score to score (Kalman), each score keeping its Beta-binomial. Score i is always predicted last,
given the other variants. Usage: noise_alts.py TRACE CHAIN DRAWS OUT.npz [WORKERS]   (cwd = repo of the trace)"""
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
gam=post["noise_gamma"].values[ix].astype(float) if "noise_gamma" in post else np.full(S,.5); gam=np.full(S,float(os.environ["GAMMA"])) if os.environ.get("GAMMA") else gam; sig=post["sigma_b"].values[ix].astype(float)[:,b_all]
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

SIZE3=os.environ.get('SIZE3')=='1'       # the three noise sizes of the fitted model instead of the continuous log-normal
DQ,NREP=.25,8; LQ=np.array([-DQ,0.,DQ]); LAM=np.arange(-1.25,1.01,DQ); VD=np.array([.125,.375,.625,.875])
avg=(N>0)&(np.abs(y*N-np.round(y*N))>.02); UI=np.random.default_rng(2026).uniform(size=n)
def kind(m):
    p=position(m); return 0 if p==0 else 1 if p>0 or m.lower().endswith("thinking") else 2          # no reasoning / reasoning / not stated
cls=np.array([kind(m) for m in names])[d.model_idx]
def corr(form,rho,p,c):
    if isinstance(rho,str): return np.stack([corr(form,float(r),p,c) for r in RHO])[:,None]        # (S,1,k,k)
    XN,XU,XP=0.,3.,1.
    for k_,v_ in re.findall(r'([nup])([\d.]+)',form[2:] if form.startswith('ar') else ''): XN,XU,XP=(float(v_),XU,XP) if k_=='n' else (XN,float(v_),XP) if k_=='u' else (XN,XU,float(v_))
    if form.startswith('ar'): form='ar'; p=np.where(p>0,np.maximum(p,1e-9)**XP+XN,p)
    r1,r2=rho if isinstance(rho,tuple) else (rho,rho**2 if form=='mode' else rho)
    rho=r1
    k=len(p); R=np.eye(k); un=np.isnan(p)
    for i in range(k):
        for j in range(i):
            g=XU if un[i] or un[j] else max(abs(p[i]-p[j]),.5)
            R[i,j]=R[j,i]=dict(flat=rho,ar=rho**g,mode=r1 if c[i]==c[j]==1 else r2,smooth=rho*np.exp(-.5*(g/r2)**2),smoothn=rho*np.exp(-.5*((g+(0 if un[i] or un[j] or c[i]==c[j] or 0 not in (c[i],c[j]) else 1))/r2)**2))[form]
    w=np.linalg.eigvalsh(R)[0]
    if w<.02: e=(.02-w)/(1-w); R=(1-e)*R+e*np.eye(k)
    return R
FRAC=os.environ.get('FRAC')=='1'
def ll(mu,op,j,r=1):
    phi=np.maximum(op-1,1e-3); a,b=mu*phi,(1-mu)*phi; Ne=N[j]*r
    if cens[j]: v=1/(1+phi); t=np.maximum(1/(v+(1-v)/Ne)-1,1e-3); return np.log(np.maximum(betainc(mu*t,(1-mu)*t,min((np.floor(C[j]*N[j]+1e-9)+.5)/N[j],1.)),1e-300))
    g=gammaln(phi)-gammaln(a)-gammaln(b)
    if N[j]<=0: return CST[j]+g+a*np.log(f["y"][j])+b*np.log1p(-f["y"][j])
    def pm(k): return gammaln(Ne+1)-gammaln(k+1)-gammaln(Ne-k+1)+g+gammaln(k+a)+gammaln(Ne-k+b)-gammaln(Ne+phi)
    k0=y[j]*Ne
    if r==1: return pm(k0)
    if FRAC: return pm(k0)+np.log(r if 0<y[j]<1 else .5*r+.5)
    if N[j]>50 and r<=k0<=Ne-r: return pm(k0)+np.log(r)
    h=np.arange(-np.ceil(r/2),np.ceil(r/2)+1); w=np.minimum(h+.5,r/2)-np.maximum(h-.5,-r/2); h,w=h[w>1e-9],w[w>1e-9]; ok=(k0+h>=-1e-9)&(k0+h<=Ne+1e-9); return np.logaddexp.reduce([np.log(w_)+pm(min(max(k0+h_,0),Ne)) for h_,w_ in zip(h[ok],w[ok])],axis=0)
def ex(a,nd_): return a.reshape(a.shape+(1,)*(nd_-a.ndim))
def mean(eta,j,s): return np.clip(C[j]+(dd[s,j][:,None]-C[j])*expit(eta),1e-9,1-1e-9)
LAW=os.environ.get('LAW','')
def sd2(mu,j,s,l=0.,G=None):
    if LAW=='link': c_=C[j]; d_=np.maximum(ex(dd[s,j],mu.ndim),c_+.05); p_=np.clip((mu-c_)/(d_-c_),0,1); m_=.5*(c_+d_); return (ex(sig[s,j],mu.ndim)*np.exp(l))**2*4*m_*(1-m_)*np.maximum(4*p_*(1-p_),MIN4)
    g=gam[s] if G is None else np.full(len(s),G); return (ex(sig[s,j],mu.ndim)*np.exp(l)*np.maximum(4*mu*(1-mu),MIN4)**ex(g,mu.ndim))**2
def lone(eta,j,s,l=0.): mu=mean(eta,j,s); return ll(mu,mu*(1-mu)/sd2(mu,j,s,l),j)
MID=os.environ.get('RES','mid')=='mid'
def llv(mu,V,j,r):
    v=mu*(1-mu)
    if np.isfinite(r): Nr=N[j]*r; be=np.maximum((V-v/Nr)/(1-1/Nr),1e-7*v); op=v/be; return ll(mu,op,j,r),op
    op=v/np.minimum(V,.98*v); ph=op-1; a,b=mu*ph,(1-mu)*ph; h=.5/N[j]
    if N[j]>50 and .02<y[j]<.98: return gammaln(ph)-gammaln(a)-gammaln(b)+(a-1)*np.log(y[j])+(b-1)*np.log1p(-y[j])-np.log(N[j]),op
    return np.log(np.maximum((1. if y[j]+h>=1 else betainc(a,b,y[j]+h))-(0. if y[j]-h<=0 else betainc(a,b,y[j]-h)),1e-300)),op
def chain_k(mus,js,order,R,s,l,r):
    ka=1-1/r; k=len(js); sh=mus[0].shape; m=np.zeros(sh+(k,)); P=np.broadcast_to(R,sh+(k,k)).copy(); L=[]
    def parts(mu,j): s2=sd2(mu,j,s,l); b2=np.maximum(mu*(1-mu)-s2,0)/N[j] if N[j]>0 else np.zeros_like(s2); return s2,s2+ka*b2,(1-ka)*b2
    for q,t in enumerate(order):
        j,mu0=js[t],mus[t]; mu=mu0
        if q: mu=np.clip(expit(np.log(mu0)-np.log1p(-mu0)+np.clip(np.sqrt(parts(mu0,j)[1])/(mu0*(1-mu0))*m[...,t],-30,30)),1e-9,1-1e-9)
        s2,c2,i2=parts(mu,j); pt=np.maximum(P[...,t,t],1e-4); v=mu*(1-mu); i2=(1-ka)*np.maximum(v-s2*pt,0)/N[j] if N[j]>0 else i2
        if N[j]<=0 or q==0 or cens[j]: op=v/(s2 if q==0 else np.minimum(np.maximum(c2*pt+i2-(v/N[j] if N[j]>0 else 0),1e-7*v),v) if cens[j] else c2*pt); L.append(ll(mu,op,j))
        else: lq_,op=llv(mu,c2*pt+i2,j,r); L.append(lq_)
        if q<len(order)-1:
            own=np.minimum(c2*pt,v); var=own+i2; c=np.sqrt(c2); col=P[...,:,t].copy(); g=col*(c/var)[...,None]
            m+=g*((y[j]-mu)*(c/np.sqrt(parts(np.clip(.5*(mu+y[j]),1e-9,1-1e-9),j)[1])))[...,None]; P-=(g*c[...,None])[...,:,None]*col[...,None,:]
    return L,mu,op
def chain_kf(mus,js,order,R,s,l,r):
    '''the shared part of the sampling error does not fade with effort distance: a second state w, common to the group'''
    ka=1-1/r; k=len(js); sh=mus[0].shape; m=np.zeros(sh+(k+1,)); R1=np.zeros((R.shape[:-2] if R.ndim>2 else ())+(k+1,k+1)); R1[...,:k,:k]=R; R1[...,k,k]=1; P=np.broadcast_to(R1,sh+(k+1,k+1)).copy(); L=[]
    def parts(mu,j): s2=sd2(mu,j,s,l); b2=np.maximum(mu*(1-mu)-s2,0)/N[j] if N[j]>0 else np.zeros_like(s2); return np.sqrt(s2),np.sqrt(ka*b2),(1-ka)*b2,s2
    for q,t in enumerate(order):
        j,mu0=js[t],mus[t]; mu=mu0
        if q: a,c,_,_=parts(mu0,j); mu=np.clip(expit(np.log(mu0)-np.log1p(-mu0)+np.clip((a*m[...,t]+c*m[...,k])/(mu0*(1-mu0)),-30,30)),1e-9,1-1e-9)
        a,c,i2,s2=parts(mu,j); v=mu*(1-mu); HP=a[...,None]*P[...,t,:]+c[...,None]*P[...,k,:]; V=np.maximum(a*HP[...,t]+c*HP[...,k],1e-4*s2)
        if N[j]<=0 or q==0 or cens[j]: op=v/(s2 if q==0 else np.minimum(np.maximum(V+i2-(v/N[j] if N[j]>0 else 0),1e-7*v),v) if cens[j] else V); L.append(ll(mu,op,j))
        else: lq_,op=llv(mu,V+i2,j,r); L.append(lq_)
        if q<len(order)-1:
            var=np.minimum(V,v)+i2; am,cm,_,_=parts(np.clip(.5*(mu+y[j]),1e-9,1-1e-9),j); g=HP/var[...,None]; m+=g*((y[j]-mu)*np.sqrt((s2+c*c)/(am*am+cm*cm)))[...,None]; P-=g[...,:,None]*HP[...,None,:]
    return L,mu,op
def chain_ll(mus,js,order,R,s,l=0.,r=1.):
    if r<0: return chain_kf(mus,js,order,R,s,l,-r)
    if r!=1: return chain_k(mus,js,order,R,s,l,r)
    k=len(js); sh=mus[0].shape; m=np.zeros(sh+(k,)); P=np.broadcast_to(R,sh+(k,k)).copy(); L=[]
    for q,t in enumerate(order):
        j,mu0=js[t],mus[t]; mu=mu0
        if q: mu=np.clip(expit(np.log(mu0)-np.log1p(-mu0)+np.clip(np.sqrt(sd2(mu0,j,s,l))/(mu0*(1-mu0))*m[...,t],-30,30)),1e-9,1-1e-9)
        s2=sd2(mu,j,s,l); pt=np.maximum(P[...,t,t],1e-4); v=mu*(1-mu); op=v/(s2*pt); L.append(ll(mu,op,j))
        if q<len(order)-1:
            own=np.minimum(s2*pt,v); var=own+((v-own)/N[j] if N[j]>0 else 0.); col=P[...,:,t].copy(); g=col*(np.sqrt(s2)/var)[...,None]
            m+=g*((y[j]-mu)*(np.sqrt(s2/sd2(np.clip(.5*(mu+y[j]),1e-9,1-1e-9),j,s,l)) if MID else 1.))[...,None]; P-=(g*np.sqrt(s2)[...,None])[...,:,None]*col[...,None,:]
    return L,mu,op
def lse(a,ax): m=a.max(ax,keepdims=True); return np.log(np.exp(a-m).sum(ax))+m.squeeze(ax)
LO=np.arange(-1.75,1.76,.5)
def chain_own(mus,js,order,R,nug,s,l,lw):
    '''common part ~ N(0, R - nug I), own part of size nug x a random factor per score (heavy tails): filtered with the mean gain'''
    k=len(js); sh=mus[0].shape; m=np.zeros(sh+(k,)); P=np.broadcast_to(R-nug*np.eye(k),sh+(k,k)).copy(); L=[]
    for q,t in enumerate(order):
        j,mu0=js[t],mus[t]; mu=mu0
        if q: mu=np.clip(expit(np.log(mu0)-np.log1p(-mu0)+np.clip(np.sqrt(sd2(mu0,j,s,l))/(mu0*(1-mu0))*m[...,t],-30,30)),1e-9,1-1e-9)
        s2=sd2(mu,j,s,l); pt=np.maximum(P[...,t,t],0); v=mu*(1-mu); op=v[...,None]/(s2[...,None]*(pt[...,None]+nug*np.exp(2*LO))); lc=ll(mu[...,None],op,j)+lw; lt=lse(lc,-1); L.append(lt)
        if q<len(order)-1:
            own=np.minimum(v[...,None]/op,v[...,None]); var=own+((v[...,None]-own)/N[j] if N[j]>0 else 0.); ig=(np.exp(lc-lt[...,None])/var).sum(-1); col=P[...,:,t].copy(); g=col*(np.sqrt(s2)*ig)[...,None]
            m+=g*(y[j]-mu)[...,None]; P-=(g*np.sqrt(s2)[...,None])[...,:,None]*col[...,None,:]
    return L,mu,op,lc
def nw(tau,lq): w=-.5*((LAM-lq)/tau)**2; return w-logsumexp(w)
SCALE=[(k,t) for k in ("score","relbench","model","release") for t in (.2,.35,.5)]; ACC=(.01,.03,.08); KAP=[("all",2),("all",4),("averaged",2),("averaged",4)]
SHARE=[("flat",.3),("flat",.5),("flat",.7),("mode",.4),("mode",.6),("mode",.8),("smooth",.6),("smooth",.9)]; GAMS=(.5,.65,.8,1.)
CONF=["none"]+[f"scale-{k}:{t}" for k,t in SCALE]+[f"accident:{e}" for e in ACC]+[f"items-{k}:{r}" for k,r in KAP]+[f"share-{a}:{r}" for a,r in SHARE]+[f"gamma:{g}" for g in GAMS]
COMBO=[c for c in os.environ.get("COMBO","").split(",") if c]                               # e.g. share-flat:0.3+scale-release:0.35
if COMBO: CONF=["none"]+COMBO
CONF=[c for c in CONF]
RHO=post["noise_rho"].values[ix].astype(float) if "noise_rho" in post else None
def par(s):
    if "~" in s: a,r=s.split("~"); return (par(a),"r",float(r))
    return par0(s)
par0=lambda s:"own" if s=="own" else tuple(map(float,s.split('/'))) if '/' in s else float(s)
_r=np.random.default_rng(20261222); NU=8.; Z=_r.standard_normal((M,96))/np.sqrt(_r.chisquare(NU,size=(M,1))/NU); K0=f["A"].shape[2]
WITHV=os.environ.get("VARIANTS","1")=="1"; oz=post["lin_offset_z"].values[ix].astype(float); os_=post["lin_offset_sd"].values[ix].astype(float); rowof={int(m):i for i,m in enumerate(np.asarray(lin.row_idx))}; og=np.asarray(lin.offset_group)
OFFRHO=float(os.environ.get('OFFRHO',0))
def extend(b):
    '''the release level AND the gap of each of its variants, each with its own prior'''
    o,x0,(P0,h),off=b["obs"],b["x0"],b["prior"],b["off"]; mo=d.model_idx[o]; A=f["A"][:,b_all[o]]; vs=np.unique(mo)
    if not WITHV or int(vs[0]) not in rowof: return o,x0,off,P0,h,b["skew"],A
    V=len(vs); D_=K0*(1+V); Ax=np.zeros((S,len(o),D_)); Ax[:,:,:K0]=A; X=np.zeros((S,D_)); X[:,:K0]=x0; P=np.zeros((S,D_,D_)); P[:,:K0,:K0]=P0; H=np.zeros((S,D_)); H[:,:K0]=h
    for v,m in enumerate(vs):
        w=slice(K0*(1+v),K0*(2+v)); js=np.flatnonzero(mo==m); Ax[:,js,w]=A[:,js]; of=off[:,js[0]]; X[:,w]=of; mean_o=of-os_[:,None]*oz[:,og[rowof[int(m)]]]
        P[:,w,w]=np.eye(K0)/os_[:,None,None]**2; H[:,w]=mean_o/os_[:,None]**2
    if OFFRHO:
        pv=np.array([position(names[m]) for m in vs]); Ri=np.linalg.inv(corr('ar',OFFRHO,pv,np.ones(V,int)) if V>1 else np.eye(1)); mo_=np.stack([X[:,K0*(1+v):K0*(2+v)]-os_[:,None]*oz[:,og[rowof[int(m)]]] for v,m in enumerate(vs)],1)
        P[:,K0:,K0:]=np.kron(Ri,np.eye(K0))[None]/os_[:,None,None]**2; H[:,K0:]=np.einsum("sij,sj->si",P[:,K0:,K0:],mo_.reshape(S,-1))
    return o,X,None,P,H,b["skew"],Ax
def block(args):
    bi,o,x0,off,P0,h,skew,A=args; K=x0.shape[1]; D=f["D"][:,b_all[o]]; J=len(o); al=np.arange(S)
    off_=-D if off is None else np.einsum("sjk,sjk->sj",A,off)-D; F=lambda e:np.stack([lone(e[:,[q]],o[q],al)[:,0] for q in range(J)],1)
    x=x0.copy(); H=1e-3
    for it in range(12):
        e=np.einsum("sjk,sk->sj",A,x)+off_; a,p_,m_=F(e),F(e+H),F(e-H); g1=(p_-m_)/(2*H); w=np.maximum(-(p_-2*a+m_)/H**2,1e-8)
        gr=np.einsum("sj,sjk->sk",g1,A)+h-np.einsum("skl,sl->sk",P0,x); P=np.einsum("sj,sjk,sjl->skl",w,A,A)+P0
        if skew is not None: _,u1,u2=il.skew_terms(x[:,:K0],skew); gr[:,:K0]+=u1; P[:,:K0,:K0]+=np.maximum(-u2,1e-8)[:,:,None]*np.eye(K0)
        st=np.clip(np.linalg.solve(P,gr[...,None])[...,0],-1,1); x=x+st
        if np.abs(st).max()<1e-5: break
    Ls=np.linalg.cholesky(np.linalg.inv(P)*(1+1/np.sqrt(K))**2+1e-10*np.eye(K)); z=Z[:,:K]; xs=x[:,None]+np.einsum("mk,slk->sml",z,Ls)
    lp=-.5*np.einsum("smk,skl,sml->sm",xs,P0,xs)+np.einsum("smk,sk->sm",xs,h)+.5*(NU+K)*np.log1p((z**2).sum(-1)/NU)[None]
    if skew is not None: lp=lp+il.skew_terms(xs[...,:K0],tuple(q[:,None,:] for q in skew))[0].sum(-1)
    eta=np.einsum("smk,sjk->smj",xs,A)+off_[:,None,:]; mus=[mean(eta[...,q],o[q],al) for q in range(J)]
    bn_=b_all[o]; grp=[np.flatnonzero(bn_==b) for b in np.unique(bn_)]; multi=[g for g in grp if len(g)>1]; res={}
    cache={}; ESS=[]; ESS2=[]; part=dict(score=[[q] for q in range(J)],relbench=grp,model=[np.flatnonzero(d.model_idx[o]==m) for m in np.unique(d.model_idx[o])],release=[np.arange(J)])
    def finish(q,W,l,mu,op,r=1):
        """W, l, mu, op (S, comps): log density of score q and its PIT share"""
        den=lse(W,1); c=np.exp(W-W.max(1,keepdims=True)).cumsum(1); rg=np.random.default_rng([bi,q,ch]); u=(np.arange(NREP)+rg.uniform(size=(S,1)))/NREP*c[:,-1:]
        i=np.stack([np.searchsorted(c[s],u[s]) for s in range(S)]).clip(0,W.shape[1]-1); s=al[:,None]; a=mu[s,i]; ph=np.maximum(op[s,i]-1,1e-3); v=rg.beta(np.maximum(a*ph,1e-9),np.maximum((1-a)*ph,1e-9)); j=o[q]; ob=float(y[j]); tie=1e-12
        if N[j]>0: ni=max(int(round(N[j]*r)),1); v=rg.binomial(ni,v)/ni; tie=.5/N[j]-1e-9
        be=(v<=C[j]+tie)*UI[j] if cens[j] else np.where(np.abs(v-ob)<=tie,UI[j],v<ob); return lse(W+l,1)-den,be.mean(1)
    def mixture(parts,lt,mt,ot,lw,r=None):
        """clusters sharing one component; lt (S,M,C) per score"""
        T=[sum(lt[q] for q in p)+lw for p in parts]; Lc=[lse(t,-1) for t in T]; tot=lp+sum(Lc); R=[None]*J; ESS.append(1/(np.exp(tot-lse(tot,1)[:,None])**2).sum(1).mean())
        for p,t,c in zip(parts,T,Lc):
            for q in p: W=(tot-c)[...,None]+t-lt[q]; sh=W.shape; fl=lambda a:np.broadcast_to(a,sh).reshape(S,-1); R[q]=finish(q,fl(W),fl(lt[q]),fl(mt[q]),fl(ot[q]),1 if r is None else r[q])
        return np.stack([a[0] for a in R],1),np.stack([a[1] for a in R],1)
    def tab(l,G=None,rr=None,mu=None):
        """per score: ll, mean, 1 + phi on the components l (log scale factors)"""
        a,b,c=[],[],[]
        for q in range(J):
            m=(mus[q] if mu is None else mu[q])[...,None] if np.ndim(l) else mus[q]; w=m*(1-m)/sd2(m,o[q],al,l,G); a.append(ll(m,w,o[q],1 if rr is None else rr[q])); b.append(m); c.append(w)
        return a,b,c
    def shared(form,rho,scale=None,tau=0.,lq=0.,ident=None):
        """correlated noise in the groups; optional common scale factor per release or per release x benchmark"""
        r=1.; ck0=rho
        if isinstance(rho,tuple) and len(rho)==3: rho,_,r=rho
        ls=[lq] if scale is None else [lq+x*tau for x in (-3**.5,0.,3**.5)] if SIZE3 else list(LAM); lw=np.zeros(1) if scale is None else np.log([1/6,2/3,1/6]) if SIZE3 else nw(tau,lq); nl=len(ls); ck=(form,ck0)+tuple(ls); new=ck not in cache; TG,PR=cache.setdefault(ck,({},{}))
        for gi,g in enumerate(grp if new else []):
            js=[o[q] for q in g]; ms=[mus[q] for q in g]
            if len(g)==1:
                q=g[0]; w=[mus[q]*(1-mus[q])/sd2(mus[q],o[q],al,l) for l in ls]; TG[gi]=np.stack([ll(mus[q],w_,o[q]) for w_ in w],-1); PR[q]=(np.zeros_like(TG[gi]),TG[gi],np.repeat(mus[q][...,None],nl,-1),np.stack(w,-1)); continue
            R=corr(form,rho,pos[js],cls[js]); od=list(np.argsort(np.where(np.isnan(pos[js]),99,pos[js]),kind="stable")); TG[gi]=np.stack([sum(chain_ll(ms,js,od,R,al,l,r)[0]) for l in ls],-1)
            for t,q in enumerate(g):
                c=[chain_ll(ms,js,[i_ for i_ in od if i_!=t]+[t],R,al,l,r) for l in ls]; PR[q]=(np.stack([sum(a[0][:-1]) for a in c],-1),np.stack([a[0][-1] for a in c],-1),np.stack([a[1] for a in c],-1),np.stack([a[2] for a in c],-1))
        R_=[None]*J
        ESS2.append(0)
        if scale=="relbench": Lg={k:lse(v+lw,-1) for k,v in TG.items()}; tot=lp+sum(Lg.values())
        else: tot=lp[...,None]+lw+sum(TG.values())
        w1=lse(tot,-1) if tot.ndim==3 else tot; ESS2[-1]=1/(np.exp(w1-lse(w1,1)[:,None])**2).sum(1).mean()
        for gi,g in enumerate(grp):
            for q in g: W=(tot-Lg[gi])[...,None]+lw+PR[q][0] if scale=="relbench" else tot-TG[gi]+PR[q][0]; R_[q]=finish(q,W.reshape(S,-1),PR[q][1].reshape(S,-1),PR[q][2].reshape(S,-1),PR[q][3].reshape(S,-1),(min(abs(r),64.) if len(g)>1 else 1))
        return np.stack([a[0] for a in R_],1),np.stack([a[1] for a in R_],1)
    def ownmix(form,rho,tau,lq):
        lw=-.5*((LO+tau**2)/tau)**2; lw=lw-lse(lw,0); r1=rho[0] if isinstance(rho,tuple) else rho; TG=[]; PR={}
        for g in grp:
            js=[o[q] for q in g]; ms=[mus[q] for q in g]; R=corr(form,rho,pos[js],cls[js]); nug=min(1-r1,max(np.linalg.eigvalsh(R)[0]-1e-6,.02)); od=list(np.argsort(np.where(np.isnan(pos[js]),99,pos[js]),kind="stable")); TG.append(sum(chain_own(ms,js,od,R,nug,al,lq,lw)[0]))
            for t,q in enumerate(g): PR[q]=chain_own(ms,js,[r for r in od if r!=t]+[t],R,nug,al,lq,lw)
        tot=lp+sum(TG); R_=[None]*J
        for gi,g in enumerate(grp):
            for q in g:
                L,mu,op,lc=PR[q]; W=(tot-TG[gi]+sum(L[:-1]))[...,None]+lw; sh=W.shape; R_[q]=finish(q,W.reshape(S,-1),(lc-lw).reshape(S,-1),np.broadcast_to(mu[...,None],sh).reshape(S,-1),op.reshape(S,-1))
        return np.stack([a[0] for a in R_],1),np.stack([a[1] for a in R_],1)
    single=part["score"]; full=tab(LAM) if any(c.startswith("scale") or c=="none" for c in CONF) else None; i0=int(np.argmin(np.abs(LAM)))
    pick=lambda T,i:[[a[...,[i]] if a.shape[-1]>1 else a for a in t] for t in T]; z1=np.zeros(1)
    for c in CONF:
        for qi,lq in enumerate(LQ):
            if c=="none": r=mixture(single,*pick(full,i0+qi-1),z1)
            elif "+" in c:
                a,b=c.split("+"); fo,rho=a[6:].split(":"); sc,tau=b[6:].split(":"); r=ownmix(fo,par(rho),float(tau),lq) if sc=='own' else shared(fo,par(rho),sc,float(tau),-float(tau)**2+lq)
            elif c.startswith("scale"): k,tau=c[6:].split(":"); tau=float(tau); r=mixture(part[k],*full,nw(tau,-tau**2+lq))
            elif c.startswith("accident"):
                e=float(c.split(":")[1])
                if (qi,"acc") not in res:
                    v=np.r_[1.,VD]; mt=[C[o[q]]+(mus[q][...,None]-C[o[q]])*v for q in range(J)]; mt=[np.clip(m,1e-9,1-1e-9) for m in mt]; ot=[m*(1-m)/sd2(m,o[q],al,lq) for q,m in enumerate(mt)]; res[qi,"acc"]=([ll(m,w,o[q]) for q,(m,w) in enumerate(zip(mt,ot))],mt,ot)
                r=mixture(single,*res[qi,"acc"],np.log(np.r_[1-e,np.full(4,e/4)]))
            elif c.startswith("items"): k,rr=c[6:].split(":"); rr=[float(rr) if N[j]>0 and (k=="all" or avg[j]) else 1 for j in o]; r=mixture(single,*tab(np.array([lq]),rr=rr),z1,rr)
            elif c.startswith("gamma"): r=mixture(single,*tab(np.array([lq]),G=float(c.split(":")[1])),z1)
            elif not multi: r=res["none",qi]
            else: fo,rho=c[6:].split(":"); r=shared(fo,par(rho),lq=lq)
            res[c,qi]=r
    m0=np.stack([m.mean(1) for m in mus],1); bs=np.where(N[o]>0,m0*(1-m0)/np.where(N[o]>0,N[o],1),0.); own=np.stack([sd2(m0[:,[q]],o[q],al)[:,0] for q in range(J)],1)
    return o,{k:v for k,v in res.items() if k[1]!="acc"},(bs/(bs+own)).mean(0),(K,J,ESS[1],min(ESS2) if ESS2 else np.nan)
if __name__=="__main__":
    t0=time.time(); jobs=[(i,*extend(b)) for i,b in enumerate(il.block_priors(f))]; jobs.sort(key=lambda j:-len(j[1])*(1+(len(j[1])-len(set(b_all[j[1]])))))
    LD=np.full((len(CONF),3,S,n),np.nan,np.float32); PI=np.full((len(CONF),3,S,n),np.nan,np.float32); BS=np.zeros(n); EE=[]
    with mp.get_context("fork").Pool(NW) as pool:
        for o,res,bs,es in pool.imap_unordered(block,jobs,chunksize=1):
            BS[o]=bs; EE.append(es)
            for i,c in enumerate(CONF):
                for q in range(3): LD[i,q][:,o],PI[i,q][:,o]=res[c,q]
    np.savez(out,LD=LD,PI=PI,conf=np.array(CONF),model=names[d.model_idx].astype(str),benchmark=bn[b_all].astype(str),rel=rel,pos=pos,cls=cls,avg=avg,bs=BS,N=N,keep=~boundary_mask(d),cens=cens)
    EE=np.array(EE); print("ESS of",M,"by block size:",{f"{a}-{b}":(int(((EE[:,0]>=a)&(EE[:,0]<=b)).sum()),np.nanquantile(EE[(EE[:,0]>=a)&(EE[:,0]<=b)][:,2],[.05,.5]).round(0).tolist(),np.nanquantile(EE[(EE[:,0]>=a)&(EE[:,0]<=b)][:,3],[.05,.5]).round(0).tolist()) for a,b in ((1,4),(5,8),(9,16),(17,96)) if ((EE[:,0]>=a)&(EE[:,0]<=b)).any()},"offset sd",os_.mean().round(3)); print(out.rsplit("/",1)[-1],"nan",int(np.isnan(LD).sum()),"none vs share",round(float((LD[-1,1]-LD[0,1]).mean(0).sum()),1),round(time.time()-t0),"s",flush=True)
