import sys,re,warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, collections
sys.path.insert(0,"4_diagnostics"); import integrated_loo as il
from multiaxis_eci.models import mirt
tr=Path("5_outputs/data20261215/mirt_lineageprior_lineagebm_floorcens_noisegamma_k1/trace_mirt_k1_lineageprior_lineagebm_floorcens_noisegamma.nc")
f=il.load_fit(tr,[0]); d,lin=f["data"],f["lin"]
def position(m):
    s=m.rsplit("_",1)[-1].lower() if "_" in m else ""
    if s in ("none","chat") or m.endswith("-instant"): return 0.
    if s in ("minimal","low","medium","high","xhigh","max"): return dict(minimal=.5,low=1,medium=2,high=3,xhigh=4,max=5)[s]
    q=re.fullmatch(r"(\d+)k",s); return 1+np.log2(int(q[1]))/2 if q else np.nan
nm=d.mlookup.sort_values("model_idx")["model"].astype(str).to_numpy(); g,n=mirt.relbench_groups(d,lin); p=np.array([position(m) for m in nm])
G=collections.defaultdict(list)
for i,x in enumerate(g):
    if x>=0: G[x].append(int(d.model_idx[i]))
print("groups",n,"scores",(g>=0).sum(),"sizes",collections.Counter(len(v) for v in G.values()))
nn=[sum(np.isnan(p[v])) for v in G.values()]; print("unstated per group",collections.Counter(nn)," scores in groups with exactly 1 unstated",sum(len(v) for v,k in zip(G.values(),nn) if k==1))
print("groups with a tie among stated",sum(len(set(p[v][~np.isnan(p[v])]))<sum(~np.isnan(p[v])) for v in G.values()))
print("same model twice in a group",sum(len(set(v))<len(v) for v in G.values()))
c=collections.Counter(tuple(sorted(nm[m] for m in v)) for v in G.values() if np.isnan(p[v]).any()); print(len(c)); [print(k,x) for x,k in c.most_common(45)]
u=collections.Counter(nm[m] for v in G.values() for m in v if np.isnan(p[m])); print(len(u),u.most_common(70))
print("level columns", [a for a in dir(lin) if not a.startswith("_")]); print(np.asarray(lin.offset_group)[:10], getattr(lin,"group_names",None))
