import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings("ignore"); import arviz as az
from scipy.special import logsumexp
S=sys.argv[1]; kinds=sys.argv[2].split(",")
def rd(k):
    z=[]
    for c in range(6):
        if k=="base": z.append(np.load(f"{S}/ex_base_{c}.npz")); continue
        q=[np.load(f"{S}/fx_{k}_{c}_{o}.npz") for o in range(4)]; w=dict(q[0]); w["LD"]=np.concatenate([a["LD"] for a in q]); w["below"]=np.concatenate([a["below"] for a in q]); z.append(w)
    ld=np.concatenate([a["LD"] for a in z]).astype(float); b=np.concatenate([a["below"] for a in z])
    lw,kk=az.psislw(-ld.T); lw=np.asarray(lw).T; per=[]
    for a in z:
        l=a["LD"].astype(float); q=np.asarray(az.psislw(-l.T)[0]).T; per.append(logsumexp(q+l,axis=0).sum())
    return dict(e=logsumexp(lw+ld,axis=0),pit=(np.exp(lw)*b).sum(0),k=np.asarray(kk),model=z[0]["model"],bench=z[0]["benchmark"],keep=z[0]["keep"],per=per)
R={k:rd(k) for k in kinds}; b=R["base"]
sys.path.insert(0,"."); L=pd.read_csv("5_outputs/data20261215/mirt_lineageprior_lineagebm_k1/lineage_map_fitted.csv").query("in_chain=='yes'").drop_duplicates("raw_string").set_index("raw_string")
rel=pd.Series(b["model"]).map(L["node"] if "node" in L else L.iloc[:,1]).fillna(pd.Series(b["model"])); key=rel+"@"+b["bench"]; size=key.map(key.value_counts()).to_numpy(); K=b["keep"]
rng=np.random.default_rng(0); rc=pd.factorize(rel)[0]
def boot(d):
    s=np.bincount(rc,d); n=len(s); return np.std([s[rng.integers(0,n,n)].sum() for _ in range(1000)])
for k in []:
    r=R[k]; assert (r["model"]==b["model"]).all() and (r["bench"]==b["bench"]).all(); d=r["e"]-b["e"]; f=lambda m:f"var {r['pit'][m&K].var():.4f} cov90 {((r['pit'][m&K]>.05)&(r['pit'][m&K]<.95)).mean():.3f} core {((r['pit'][m&K]>.25)&(r['pit'][m&K]<.75)).mean():.3f}"
    print(f"\n{k}: elpd {r['e'].sum():.1f} diff {d.sum():.1f} se {d.std()*len(d)**.5:.1f} se_release {boot(d):.1f} per-chain {np.round(r['per'],0)} k>.7 {(r['k']>.7).sum()}")
    ok=(r["k"]<.7)&(b["k"]<.7); print("  diff on k<.7 in both",round(d[ok].sum(),1))
    for n,m in (("all",size>0),("alone",size==1),("2-3",(size>1)&(size<4)),("4+",size>=4)): print(f"  {n:6s} n {(m&K).sum():5d} {f(m)} diff {d[m].sum():.1f}")
def se(d): return d.std()*len(d)**.5
A,Q=R["affinity"],R["relbench"]; d=A["e"]-Q["e"]; print("affinity - relbench",d.sum().round(1),"se",se(d).round(1),"release",boot(d).round(1))
al=size==1
for n,m in (("alone",al),("grouped",~al)):
    for k in ("relbench","affinity"): x=np.where(m,R[k]["e"]-b["e"],0); print(n,k,x.sum().round(1),"se",se(x).round(1),"release",boot(x).round(1))
t=pd.DataFrame(dict(b=b["bench"],keep=K,alone=al,rel=rel,dd=A["e"]-b["e"],**{f"p_{k}":R[k]["pit"] for k in kinds})); g=t[t.keep].groupby("b"); n=g.size(); big=n[n>=40].index
v=g[[f"p_{k}" for k in kinds]].var().loc[big]; print("benchmarks n>=40:",len(big)); print("sd of var across benchmarks",v.std().round(4).to_dict(),"| mean abs gap to .0833",(v-1/12).abs().mean().round(4).to_dict())
print("expected sd from sampling alone ~",np.sqrt((1/180/n[big]).mean()).round(4))
s=t.groupby("b").dd.sum(); print("worst",s.nsmallest(6).round(1).to_dict()); print("best",s.nlargest(6).round(1).to_dict())
x=v.p_affinity; print("widest",x.nsmallest(6).round(3).to_dict()); print("narrowest",x.nlargest(6).round(3).to_dict())
def bv(k): 
    p=R[k]["pit"]; ks=rc[K]; pk=p[K]; idx=[np.flatnonzero(ks==i) for i in range(rc.max()+1)]; o=[]
    for _ in range(400): j=np.concatenate([idx[i] for i in rng.integers(0,len(idx),len(idx))]); o.append(pk[j].var())
    return np.quantile(o,[.025,.975]).round(4)
for k in kinds: print("CI var",k,bv(k))
