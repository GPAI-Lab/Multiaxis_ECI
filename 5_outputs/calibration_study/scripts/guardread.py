import numpy as np,sys,warnings; warnings.filterwarnings("ignore")
sys.path[:0]=["2_model","4_diagnostics"]; S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
import integrated_loo as il, guardreach as G, io, contextlib
for k in("k4","k1"):
    with contextlib.redirect_stdout(io.StringIO()): d=(G.ctx1(il) if k=="k1" else il.fit_context(G.T[k]))["data"]
    z=np.load(S+f"guardreach_{k}.npz"); D=z["diff"].astype(float); C,N,O=D.shape; tot=D.sum(-1)
    b=np.array(d.blookup.sort_values("bench_idx").benchmark if "bench_idx" in d.blookup else d.blookup.benchmark).astype(str); mo=d.mlookup.sort_values("model_idx").model.astype(str).values; bi=np.asarray(d.bench_idx); mi=np.asarray(d.model_idx)
    m=D.mean((0,1)); a=np.abs(D).mean((0,1)); mu=np.median(z["mu"],0); near=np.minimum(mu,1-mu)<.01
    print(f"\n=== {k}: {C} chains x {N} draws, {O} scores | change of log lik mean {tot.mean():.2f} sd within chain {tot.std(1).mean():.2f}, min {tot.min():.1f} max {tot.max():.1f}")
    print(" expected score within 1% of 0/1:",near.sum(),"(low",(mu<.01).sum(),"high",(mu>.99).sum(),") | |change|>0.01:",(a>.01).sum(),">0.1:",(a>.1).sum())
    print(" by benchmark, sum of change:",[(b[j],int(((bi==j)&(a>.01)).sum()),round(m[bi==j].sum(),2)) for j in np.argsort([-a[bi==j].sum() for j in range(len(b))])[:6]])
    print(" near a bound, by benchmark:",sorted(((int((near&(bi==j)).sum()),b[j]) for j in range(len(b)) if (near&(bi==j)).any()),reverse=True)[:12])
    c=tot-tot.mean(1,keepdims=True); rng=np.random.default_rng(0)
    def sh(q,c):   # first-order shift in posterior sd, within-chain
        x=q-q.mean(1,keepdims=True); return np.einsum("cn,cn...->...",c,x)/(C*N)/q.reshape(C*N,-1).std(0)
    arc=np.unique(mi[np.isin(bi,[j for j in range(len(b)) if b[j].startswith("ARC-AGI")])])
    for v in("theta","A","D","sigma_b","ceiling_d","noise_rho","noise_kappa","noise_tau"):
        if v not in z.files: continue
        q=z[v].astype(float); s=np.nan_to_num(sh(q,c)); nul=np.array([np.quantile(np.abs(np.nan_to_num(sh(q,np.roll(c,r,0)))),[.5,.99,1]) for r in range(1,min(C,6))]).mean(0)
        lab=lambda i:(mo[i//(q.shape[-1]//len(mo))] if v=="theta" else b[i//(q.shape[-1]//len(b))] if q.shape[-1]>=len(b) else "")
        t=np.argsort(-np.abs(s))[:5]
        print(f"  {v:12s} |shift| in sd: median {np.median(np.abs(s)):.3f} 99% {np.quantile(np.abs(s),.99):.2f} max {np.abs(s).max():.2f} | by chance {nul.round(2)} |",[(lab(i)[:28],round(s[i],2),"raw %.3f"%(s[i]*q.reshape(C*N,-1)[:,i].std())) for i in t])
        if v=="theta": 
            r=s.reshape(len(mo),-1); o=np.setdiff1d(np.arange(len(mo)),arc); print("     theta: with an ARC-AGI score",len(arc),"rms",np.sqrt((r[arc]**2).mean()).round(3),"max",np.abs(r[arc]).max().round(2),"| others",len(o),"rms",np.sqrt((r[o]**2).mean()).round(3),"max",np.abs(r[o]).max().round(2))
