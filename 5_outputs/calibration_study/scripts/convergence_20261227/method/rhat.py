"""R-hat / ESS of aligned parameters, global-transform vs residual decomposition of the slow movement."""
import numpy as np
O="/private/tmp/claude-502/s/636559343959/scratchpad/conv_method/"
Z=np.load(O+"core.npz"); ok=[c for c in range(50) if c!=24]; bench=Z["bench"]
def rh(x):                       # x: chain,draw,... split r-hat
    n=x.shape[1]//2; y=np.concatenate([x[:,:n],x[:,n:2*n]],0); W=y.var(1,ddof=1).mean(0); B=y.mean(1).var(0,ddof=1); return np.sqrt((W*(n-1)/n+B)/W)
def ac(x,l): x=x-x.mean(1,keepdims=True); v=(x**2).mean((0,1)); return (x[:,l:]*x[:,:-l]).mean((0,1))/v   # within-chain (chain-mean removed)
def acg(x,l): x=x-x.mean((0,1),keepdims=True); v=(x**2).mean((0,1)); return (x[:,l:]*x[:,:-l]).mean((0,1))/v  # pooled mean: honest
def tau(x,L=(1,2,5,10,20,50,100,200)):  return [round(float(acg(x,l)),2) for l in L]
print("scalar hyperparameters: rhat | pooled autocorrelation at saved lags 1,2,5,10,20,50,100,200 (x2 = iterations)")
for v in ["tau_A_normal","tau_CD","lin_offset_sd","noise_kappa","noise_rho","noise_tau","sigma_b_mu","sigma_b_tau","effort_token_slope"]:
    x=Z[v][ok].astype(float); print(f"{v:20s} {rh(x):.3f} mean {x.mean():.3f} sd {x.std():.3f}",tau(x))
for v in ["lin_drift","lin_spread","theta_skew_alpha","variant_base_mu","effort_dir"]:
    for k in range(4):
        x=Z[v][ok][...,k].astype(float); print(f"{v+str(k+1):20s} {rh(x):.3f} mean {x.mean():.3f} sd {x.std():.3f}",tau(x))
A=Z["A"][ok].astype(float); D=Z["D"][ok].astype(float); sb=np.log(Z["sigma_b"][ok].astype(float)); g=Z["gap"][ok].astype(float)
RA=rh(A); print("A rhat per axis: median",np.median(RA,0).round(3),"max",RA.max(0).round(3),"share>1.1",(RA>1.1).mean(0).round(2))
for k in range(4):
    i=np.argsort(-RA[:,k])[:7]; print(" axis",k+1,[(bench[j][:22],round(float(RA[j,k]),2),"m",round(float(A[...,j,k].mean()),2),"sd",round(float(A[...,j,k].std()),2)) for j in i])
RD=rh(D); i=np.argsort(-RD)[:10]; print("D rhat median",np.median(RD).round(3),"max",RD.max().round(3),[(bench[j][:22],round(float(RD[j]),2)) for j in i])
Rs=rh(sb); i=np.argsort(-Rs)[:8]; print("log sigma_b rhat median",np.median(Rs).round(3),"max",Rs.max().round(3),[(bench[j][:22],round(float(Rs[j]),2)) for j in i])
rs=A.sum(-1); Rr=rh(rs); i=np.argsort(-Rr)[:8]; print("row sum of A rhat median",np.median(Rr).round(3),"max",Rr.max().round(3),[(bench[j][:22],round(float(Rr[j]),2)) for j in i])
sh=A/rs[...,None]; Rh=rh(sh); print("shares rhat median/axis",np.median(Rh,0).round(3),"max",Rh.max(0).round(3))
