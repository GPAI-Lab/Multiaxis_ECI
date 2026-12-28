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
def build(v):
    os.environ["MX_ITEM_SHARE"]=v; sys.argv=["fit.py"]+"--K 1 --lineage-prior --lineage-bm --chains 1 --seed 44 --draws 2 --tune 2 --skip-baseline".split()
    try: runpy.run_path("3_fit/fit.py",run_name="__main__")
    except Stop: pass
    return got.pop("m")
m0,m1=build(""),build("1"); V=lambda m:[m.rvs_to_values[v] for v in m.free_RVs]
def fl(m,n):
    o=m["obs"].owner; x=[x for x in o.inputs if getattr(x,"ndim",0)==1 and x.type.dtype.startswith("float")][-n:]
    return m.compile_fn(m.replace_rvs_by_values(x),inputs=V(m),on_unused_input="ignore")
a0,a1=fl(m0,4),fl(m1,5); lp0,lp,g=m0.compile_logp(),m1.compile_logp(),m1.compile_dlogp(); ob0,ob1=m0.compile_logp(m0["obs"],sum=False),m1.compile_logp(m1["obs"],sum=False)
sb=m1.compile_fn(m1.replace_rvs_by_values([m1["sigma_b"]]),inputs=V(m1),on_unused_input="ignore")
ip=m1.initial_point(); kr=[k for k in ip if "noise_rho" in k][0]; kk=[k for k in ip if "noise_kappa" in k][0]; rng=np.random.default_rng(0); d=keep["d"]; st=keep["steps"]; raised=np.zeros(d.n_obs,bool); raised[keep["raised"]]=True
y=np.asarray(d.scores,float).clip(0,1); print("> free params",sum(np.size(v) for v in ip.values()),"grouped",sum(len(r) for r,_ in st),"censored in a group, not first",sum(raised[r].sum() for r,_ in st[1:]))
fv=lambda x:max(4*x*(1-x),4e-4)
def ref(mu,sig,rho,ka,N):
    out,be,sc=mu.copy(),(sig**2*np.maximum(4*mu*(1-mu),4e-4)),np.ones(len(mu))
    for i in range(len(st[0][0])):
        m=0.;P=1.
        for t,(r,gg) in enumerate(st):
            if len(r)<=i: break
            j=r[i]; x=min(max(mu[j],1e-9),1-1e-9); c2=lambda z:sig[j]**2*fv(z)+(ka*max(fv(z)/4-sig[j]**2*fv(z),0)/N[j] if N[j]>0 else 0)
            if t: c=rho**gg[i]; m*=c; P=max(c*c*P+1-c*c,1e-4); x=1e-9+(1-2e-9)*expit(np.log(x/(1-x))+np.clip(np.sqrt(c2(x))/(fv(x)/4)*m,-30,30))
            s2,v=sig[j]**2*fv(x),fv(x)/4; own=(1-ka)*max(v-s2*P,0)/N[j] if N[j]>0 else 0.; tot=min(c2(x)*P,v)+own; out[j]=x; be[j]=s2
            if t:
                q=0 if N[j]<=0 else (1 if raised[j] else 1-ka)/N[j]; be[j]=min(max((tot-q*v)/(1-q),1e-7*v),v); sc[j]=1 if N[j]<=0 or raised[j] else 1/(1-ka)
            m+=P*np.sqrt(c2(x))/tot*(y[j]-x)*np.sqrt(c2(x)/c2(.5*(x+y[j]))); P*=1-min(c2(x)*P/tot,1)
    return out,be,sc
def pmf(a,b,N,k,sc):
    n=N*sc; K=k*sc; l=gammaln(n+1)-gammaln(K+1)-gammaln(n-K+1)+gammaln(K+a)+gammaln(n-K+b)-gammaln(n+a+b)-gammaln(a)-gammaln(b)+gammaln(a+b); return l+np.log(np.where((k>0)&(k<N),sc,.5*sc+.5))
for t in range(3):
    q={x:v+.25*t*rng.standard_normal(np.shape(v)) for x,v in ip.items()}; q0={k:v for k,v in q.items() if k!=kk}; o0=a0(q0); A0,B0,N=o0[0],o0[1],np.asarray(o0[2]); sg=sb(q); sg=np.asarray(sg[0] if isinstance(sg,(list,tuple)) else sg)[d.bench_idx]
    q[kk]=np.array(-40.); e0,e1=np.asarray(ob0(q0)).ravel(),np.asarray(ob1(q)).ravel(); print("> kappa~0: worst gap in the log-likelihood of a score",np.abs(e0-e1).max())
    qr={**q,kr:np.array(-40.)}; o=a0({k:v for k,v in qr.items() if k!=kk}); mu=o[0]/(o[0]+o[1])
    for r,ka in ((.5,.3),(.9,.5),(.97,.9)):
        q[kr]=np.array(np.log(r/(1-r))); q[kk]=np.array(np.log((ka/.99)/(1-ka/.99))); A,B,_,k,sc=a1(q); m,be,s_=ref(mu,sg,r,ka,N); x=np.maximum(m*(1-m),1e-4); op=x/be; L=np.asarray(ob1(q)).ravel(); it=(N>0)&~raised; print(f">  rho {r} kappa {ka}: mean gap {np.abs(A/(A+B)-m).max():.1e} precision gap {np.abs((A+B+1)/op-1).max():.1e} scale gap {np.abs(sc-s_).max():.1e} pmf gap {np.abs(L-pmf(A,B,N,k,s_))[it].max():.1e} | logp {float(lp(q)):.1f} base {float(lp0(q0)):.1f}")
    q[kr]=np.array(np.log(.85/.15)); q[kk]=np.array(0.); gr=g(q); names=[v.name for v in V(m1)]; off=np.r_[0,np.cumsum([np.size(q[n]) for n in names])]
    if t:
        e=1e-5; w=[]
        for n in names:
            u=rng.standard_normal(np.shape(q[n])); a={**q,n:q[n]+e*u}; b={**q,n:q[n]-e*u}; fd=(float(lp(a))-float(lp(b)))/(2*e); an=float((gr[off[names.index(n)]:off[names.index(n)+1]]*np.ravel(u)).sum()); w.append((abs(fd-an)/(1+abs(an)),n,round(an,2)))
        print(">  gradient: worst relative gap",[(f"{x[0]:.1e}",x[1],x[2]) for x in sorted(w)[-3:]])
for n,m,G in (("base",m0,m0.compile_dlogp()),("item share",m1,g)):
    p={k:v for k,v in ip.items() if k in [v.name for v in V(m)]}; t0=time.time(); [G(p) for _ in range(100)]; print("> gradient ms",n,round((time.time()-t0)*10,2))
J=[{k:v+rng.uniform(-1,1,np.shape(v)) for k,v in ip.items()} for _ in range(60)]
for n,f,G in (("base",lp0,m0.compile_dlogp()),("item share",lp,g)):
    X=[{k:v for k,v in j.items() if n!="base" or k!=kk} for j in J]; L=np.array([float(f(x)) for x in X]); ok=np.isfinite(L); H=np.array([np.abs(G(x)).max() for x,o in zip(X,ok) if o]); print(f"> random starts, {n}: impossible {(~ok).sum()} | logp median {np.median(L[ok]):.3g} worst {L[ok].min():.3g} | largest gradient median {np.median(H):.2g} worst {H.max():.2g}")
