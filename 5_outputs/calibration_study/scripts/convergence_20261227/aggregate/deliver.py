"""The published chain of computations (reading on predicted scores -> two-regime trend -> crossings of the placed tiers) on any set of chains.
Tiers: the published placement draws, importance-reweighted to the set's own benchmark side (no sampling)."""
from common import *
import dataclasses, copy, time
from types import SimpleNamespace as NS
from pathlib import Path
from scipy.special import gammaln, logsumexp
from scipy.stats import beta as Beta
from multiaxis_eci.analysis import reading as rd, human_placement as hp, forecast as fc_, regimes
from multiaxis_eci.analysis.axes import load_axis_titles
from multiaxis_eci.config import CONTINUOUS_EPS
from multiaxis_eci.data import PROCESSED_FILE
from multiaxis_eci.models.mirt import NOISE_SIZE_NODES, noise_size_factors
d,fl,bn,spec=get_data(); raw=pd.read_csv(PROCESSED_FILE)
f=W+"human_scores.pkl"
if not os.path.exists(f):
    with contextlib.redirect_stdout(io.StringIO()): hp.human_scores(spec).to_pickle(f)
hs=pd.read_pickle(f); doc0=hp.load_placement(Path(O)); NAMES=[f"axis{k+1}" for k in range(4)]
titles=load_axis_titles(Path(O)); T_=[titles[n].partition(": ")[2] for n in NAMES]
rules,dropped,forced=hp.content_rules(),hp.tier_exclusions(),hp.forced_pairs()
STEP=5
class Pool:
    def __init__(s,step=STEP,arr=None):
        if arr is None: s.th=np.asarray(load("theta")[:,::step]); s.A=np.asarray(load("A")[:,::step]); s.D=np.asarray(load("D")[:,::step]); s.phi=np.asarray(load("phi_b")[:,::step]); s.cd=np.asarray(load("ceiling_d")[:,::step]); s.tau=np.load(W+"glob.npz")["noise_tau"][:,::step]
        else: s.th,s.A,s.D,s.phi,s.cd,s.tau=arr
def bb(y,a,b,n,k):
    isb=n>0; nn=np.where(isb,n,1.); kk=np.where(isb,k,.5)
    g=gammaln; r=g(nn+1)-g(kk+1)-g(nn-kk+1)+g(kk+a)+g(nn-kk+b)-g(nn+a+b)-g(a)-g(b)+g(a+b)
    return np.where(isb,r,Beta.logpdf(y,a,b))
def side(P,idx):   # medians a placement reads
    fl_=lambda x:np.median(x[idx].reshape(-1,*x.shape[2:]),0).astype(float)
    return dict(A=fl_(P.A),D=fl_(P.D),phi=fl_(P.phi),cd=fl_(P.cd),th=fl_(P.th),tau=float(np.median(P.tau[idx])))
def used(k,A):
    t=T_[k]; judged=rules.get(t,{}); sel=hp.axis_benchmarks(k,A,bench,judged,hp.axis_forced(t,t,rules,forced),set(hs.benchmark)); off=dropped.get(t,set())
    return hs[hs.benchmark.isin(sel["used"])&~pd.Series(list(zip(hs.benchmark,hs.tier)),index=hs.index).isin(off)]
def loglik(k,s,sc,th,order):   # (S,)
    oth,coef=hp._profile(s["th"],k); b=np.array([bench.index(x) for x in sc.benchmark]); t=np.array([order.index(x) for x in sc.tier]); y=sc.score.values; n=sc.n_items.values.astype(float); kk=np.clip(y,0,1)*n; yc=np.clip(y,CONTINUOUS_EPS,1-CONTINUOUS_EPS)
    c=fl[b]; dd=s["cd"][b]; A=s["A"]; sl=A[b,k]+A[b][:,oth]@coef[1]; ic=A[b][:,oth]@coef[0]-s["D"][b]; mu=c+(dd-c)/(1+np.exp(-(sl*th[:,t]+ic)))
    L=[]
    for (_,w),f in zip(NOISE_SIZE_NODES,noise_size_factors(s["tau"])):
        pr=np.maximum((1+s["phi"][b])/f**2,1.02)-1; lp=bb(yc,mu*pr,(1-mu)*pr,n,kk)
        for r in np.flatnonzero(sc.raised.values):
            top=int(np.floor(c[r]*n[r]+1e-9)); lp[:,r]=logsumexp(np.stack([bb(.5,mu[:,r]*pr[r],(1-mu[:,r])*pr[r],n[r],float(q)) for q in range(top+1)]),axis=0)
        L.append(np.log(w)+lp)
    return logsumexp(np.stack(L),axis=0).sum(1)
_full=None
def placement(P,idx):
    global _full
    if _full is None:
        q=Pool(1) if False else FULL; _full=side(q,list(range(q.A.shape[0])))
    s=side(P,idx); doc=copy.copy(doc0); doc["axes"]=[dict(a) for a in doc0["axes"]]; info=[]
    for k,a in enumerate(doc["axes"]):
        s0=used(k,_full["A"]); s1=used(k,s["A"]); lw=loglik(k,s,s1,a["draws"],a["order"])-loglik(k,_full,s0,a["draws"],a["order"]); w=np.exp(lw-lw.max()); w/=w.sum()
        S=len(w); pos=(np.arange(S)+.5)/S; a["draws"]=a["draws"][np.minimum(np.searchsorted(np.cumsum(w),pos),S-1)]
        info.append((1/(w**2).sum()/S,sorted(set(s1.benchmark)^set(s0.benchmark))))
    return doc,info,s
def deliver(P,idx,place=True):
    idx=list(idx); fl_=lambda x:x[idx].reshape(-1,*x.shape[2:]); doc,info,s=placement(P,idx) if place else (doc0,None,None)
    v=NS(A=fl_(P.A),theta=fl_(P.th),D=fl_(P.D),K=4,human_placement=doc,names=NAMES); sc,maps=rd.axis_scores(v,np.asarray(d.is_human,bool)); v2=NS(A=v.A,theta=sc,K=4,names=NAMES,human_placement=rd._placed_tiers(v,maps))
    o=dict(q=np.quantile(sc,[.1,.5,.9],axis=0).astype(np.float32),dom=[[bench[i] for i in m["bench"]] for m in maps],info=info,cx=[],fit=[],tiers=[],slope=[],cand=[],theta_med=np.median(v.theta,0))
    for k in range(4):
        i=fc_.axis_forecast_inputs(sc,k,d,raw,NAMES[k],hdi_prob=.8,A_draws=v.A); fc=i["fc"]; cx=hp.placement_crossings(v2,k,fc,NAMES[k]); cx["axis"]=k+1; o["cx"].append(cx); o["fit"].append(fc.fit_names); o["slope"].append(np.quantile(fc.slope,[.1,.5,.9])); o["cand"].append(list(i["tl"]["name"]))
        ti,dr=hp.placement_axis(v2,k); o["tiers"].append({t:np.quantile(dr[:,j],[.1,.5,.9]) for j,t in enumerate(ti)})
    o["cx"]=pd.concat(o["cx"]); return o
FULL=Pool()
if __name__=="__main__":
    t=time.time(); o=deliver(FULL,range(49)); print("seconds",round(time.time()-t,1),"placement ESS share",[round(i[0],3) for i in o["info"]])
    c=o["cx"]; print(c[["axis","tier","crossover_date_median","hdi80_low","hdi80_high","status"]].to_string())
    for k in range(4): print(k+1,T_[k],"| fit set",o["fit"][k])
    pickle.dump(o,open(W+"full.pkl","wb"))
