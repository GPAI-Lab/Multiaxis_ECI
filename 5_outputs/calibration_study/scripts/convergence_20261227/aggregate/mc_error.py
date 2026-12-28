"""Pooled Monte Carlo error of every family of quantities, chains as replicates (49 values each)."""
from common import *
import time; t=time.time(); d,fl,bn,spec=get_data(); mi,bi=np.asarray(d.model_idx),np.asarray(d.bench_idx)
res={}
def chunk(get,Q,step=600):
    o=[mc(get(slice(i,min(i+step,Q)))) for i in range(0,Q,step)]; return {k:np.concatenate([x[k] for x in o]) for k in o[0]}
def show(n,r,sel=None):
    s=slice(None) if sel is None else sel; q=lambda k,w=(.5,.95,1):"/".join(f"{np.quantile(r[k][s],a):.3f}" for a in w)
    print(f"{n:34s} n {len(r['sd'][s]):5d} | rhat {q('rhat')} | MCSE/sd: mean {q('mean_mcse')} | median {q('q0.5_mcse')} | q10,q90 {np.quantile(np.r_[r['q0.1_mcse'][s],r['q0.9_mcse'][s]],.5):.3f}/{np.quantile(np.r_[r['q0.1_mcse'][s],r['q0.9_mcse'][s]],.95):.3f}/{max(r['q0.1_mcse'][s].max(),r['q0.9_mcse'][s].max()):.3f} | q2.5,q97.5 95% {np.quantile(np.r_[r['q0.025_mcse'][s],r['q0.975_mcse'][s]],.95):.3f} | ESS min/med {r['ess'][s].min():.0f}/{np.median(r['ess'][s]):.0f}",flush=True)
print("columns: 50%/95%/max over the quantities; MCSE in posterior sd")
A=load("A"); D=load("D"); th=load("theta")
for k in range(4): res[f"A{k+1}"]=chunk(lambda s:A[:,:,s,k],102); show(f"loadings axis {k+1}",res[f"A{k+1}"])
big=[ref[:,k]**2/(ref**2).sum(1)>.2 for k in range(4)]
for k in range(4): show(f"  ... share > 0.2 on axis {k+1}",res[f"A{k+1}"],big[k])
for v in ("D","sigma_b","ceiling_d"): x=load(v); res[v]=chunk(lambda s:x[:,:,s],102); show(v,res[v])
g=np.load(W+"glob.npz"); 
for v in ("noise_rho","noise_kappa","noise_tau","sigma_b_mu","sigma_b_tau","tau_CD"): res[v]=mc(g[v][:,:,None]); r=res[v]; print(f"  {v:12s} mean {r['mean'][0]:.4f} sd {r['sd'][0]:.4f} rhat {r['rhat'][0]:.3f} MCSE/sd {r['mean_mcse'][0]:.3f}  q10/q90 {r['q0.1_mcse'][0]:.3f}/{r['q0.9_mcse'][0]:.3f}")
for k in range(4): res[f"theta{k+1}"]=chunk(lambda s:th[:,:,s,k],951,320); show(f"theta axis {k+1}",res[f"theta{k+1}"])
print("time",round(time.time()-t))
def eta(s): return np.einsum("cdnk,cdnk->cdn",np.asarray(th[:,:,mi[s]]),A[:,:,bi[s]])-D[:,:,bi[s]]
# distinct (model, benchmark) scores; stride 3 keeps it to a minute
u=np.arange(0,d.n_obs,3); mi,bi=mi[u],bi[u]; res["eta"]=chunk(eta,len(u),300); show("linear predictor, observed pairs",res["eta"])
c=fl; cd=load("ceiling_d")
def mu(s): e=eta(s); lo=c[bi[s]]; return lo+(cd[:,:,bi[s]]-lo)/(1+np.exp(-e))
res["mu"]=chunk(mu,len(u),300); show("expected score, observed pairs",res["mu"]); print("   expected score MCSE in score points: 50/95/max",np.quantile(res["mu"]["mean_mcse"]*res["mu"]["sd"]*100,[.5,.95,1]).round(2))
rng=np.random.default_rng(1); mi=rng.integers(0,951,1500); bi=rng.integers(0,102,1500); res["eta_unobs"]=chunk(eta,1500,300); show("linear predictor, random pairs",res["eta_unobs"])
pickle.dump(res,open(W+"mc_error.pkl","wb")); print("time",round(time.time()-t))
