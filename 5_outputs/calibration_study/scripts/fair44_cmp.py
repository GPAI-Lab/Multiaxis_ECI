import sys,os,numpy as np; sys.path.insert(0,"2_model")
from scipy.stats import norm
from multiaxis_eci import ppc
N=np.load(__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/Multiaxis_ECI/5_outputs/data20261215/mirt_lineageprior_lineagebm/diagnostics/integrated_pit_trace_mirt_k4_lineageprior_lineagebm.npz")
nb=np.unpackbits(N["below"],axis=-1,count=N["log_dens"].shape[-1]).astype(bool)
S={"flagship D, as published (offset not recomputed)":"D_off.npz","flagship D, same tool as new":"D_on.npz","flagship E, same tool as new":"E_on.npz"}
S={k:(lambda z:(z["log_dens"],z["below"],z["scores"]))(np.load(v)) for k,v in S.items() if os.path.exists(v)}
S["new K=4, 6 chains"]=(N["log_dens"][:6],nb[:6],N["scores"]); S["new K=4, 10 chains"]=(N["log_dens"],nb,N["scores"])
rng=np.random.default_rng(0)
for k,(l,b,s) in S.items():
    keep=(s>0)&(s<1); l=l.reshape(-1,l.shape[-1]).astype(float); b=b.reshape(-1,b.shape[-1]); w,kk=ppc.loo_weights(l[:,keep]); p=np.clip((w*b[:,keep]).sum(0),0,1)
    se=np.std([p[rng.integers(0,p.size,p.size)].var() for _ in range(300)])
    print(f"{k:50s} n {p.size} var {p.var():.4f} (se {se:.4f}) cov50/90/98 {[round(float(((p>a)&(p<1-a)).mean())*100,1) for a in (.25,.05,.01)]} low1% {(p<.01).mean()*100:.1f} high1% {(p>.99).mean()*100:.1f} k>.7 {(kk>.7).sum()}",flush=True)
