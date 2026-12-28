"""Same data (2 Dec), same draws, four noise models: (1) which old solution does each favour, (2) how deep is the dip between D and E."""
import os,sys,io,json,contextlib,itertools,warnings,time; warnings.filterwarnings("ignore")
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"),"2"))
from pathlib import Path
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H/"2_model"))
import numpy as np, xarray as xr, pandas as pd
from multiaxis_eci.scripts import load
from multiaxis_eci.models.mirt import effort_chains
il=load("4_diagnostics/integrated_loo.py")
T=Path(__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
md={x["label"]:x["chains"] for x in json.load(open(str(T).replace("trace_mirt","mirt_modes_trace_mirt").replace(".nc",".json")))["modes"]}
with contextlib.redirect_stdout(io.StringIO()): ctx=il.fit_context(T)
post=xr.open_dataset(T,group="posterior"); d=ctx["data"]; ch=effort_chains(d,ctx["lin"]); B=d.bench_idx; nb=d.n_benchmarks
bench=d.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
NO={"old noise":None,"rho^gap":(.88,0.,1e-6),"+ kappa":(.85,.7,1e-6),"+ tau (adopted)":(.80,.84,.59)}
GR=np.array([.55,.7,.85,1.,1.2,1.45,1.75,2.1])
def ll(f,nz,m=1.):                                    # (S, bench) log-likelihood, sigma_b times m
    S=f["S"]; g=dict(f); g["phi"]=np.maximum((1+f["phi"])/m**2,1.02)-1
    if nz is None: g.update(tau=None,rho=None,kappa=None,chains=[])
    else: g.update(rho=np.full(S,nz[0]),kappa=np.full(S,nz[1]),tau=np.full(S,nz[2]),chains=ch)
    x=il.conditional_loglik(g); out=np.zeros((S,nb)); np.add.at(out.T,B,x.T); return out
def prof(f,nz):                                       # sigma_b re-fitted per benchmark, common factor over the draws
    ls=.5*np.log(1/(1+f["phi"])/4)
    P=np.stack([ll(f,nz,m)-.5*((ls+np.log(m)+3.3)/.62)**2 for m in GR]); return P
t0=time.time(); W={}
for M,c in md.items():
    c=c[:3]; f=il.fit_arrays(post,c,ctx,8)
    for k,nz in NO.items():
        P=prof(f,nz); b=P.mean(1).argmax(0); W[M,k]=P[b,:,np.arange(nb)].T     # (S,bench)
print("draws' log-likelihood by solution, sigma_b re-fitted, relative to D (+ = favoured)  [sd over draws]",round(time.time()-t0),"s")
print(pd.DataFrame({k:{M:f"{W[M,k].sum(1).mean()-W['D',k].sum(1).mean():+.1f} [{W[M,k].sum(1).std():.0f}]" for M in md} for k in NO}).to_string())
g=(W["E","+ tau (adopted)"].mean(0)-W["D","+ tau (adopted)"].mean(0))-(W["E","old noise"].mean(0)-W["D","old noise"].mean(0)); o=np.argsort(-abs(g))[:12]
print("benchmarks that move E against D the most:",[(bench[i],round(float(g[i]),1)) for i in o])
PM=list(itertools.permutations(range(4)))
def pt(c): 
    f=il.fit_arrays(post,[c],ctx,60); return {k:f[k].mean(0) for k in ("A","theta","D","ceil")}|{"phi":np.exp(np.log(f["phi"]).mean(0))}
TS=np.linspace(0,1,9); base=il.fit_arrays(post,[0],ctx,len(TS)); res={k:[] for k in NO}
for a,b in zip(md["D"][:4],md["E"][:4]):
    p,q=pt(a),pt(b); c=np.corrcoef(p["A"].T,q["A"].T)[:4,4:]; pm=max(PM,key=lambda s:sum(c[i,s[i]] for i in range(4)))
    q["A"]=q["A"][:,pm]; q["theta"]=q["theta"][:,pm]; f=dict(base); s=TS.reshape(-1,*[1]*1)
    for k in ("A","theta","D","ceil"): f[k]=np.stack([(1-t)*p[k]+t*q[k] for t in TS])
    f["phi"]=np.stack([np.exp((1-t)*np.log(p["phi"])+t*np.log(q["phi"])) for t in TS])
    for k,nz in NO.items(): res[k].append(prof(f,nz).max(0).sum(-1))
print("path from D to E (4 pairs of chains): log-likelihood relative to the line between the two ends",round(time.time()-t0),"s")
for k,v in res.items():
    v=np.array(v); r=v-((1-TS)*v[:,:1]+TS*v[:,-1:]); print(f"  {k:18s}",r.mean(0).round(0).tolist(),"| deepest, per pair",r.min(1).round(0).tolist())
