import numpy as np,sys,warnings,io,contextlib; warnings.filterwarnings("ignore")
sys.path[:0]=["2_model","4_diagnostics","/private/tmp/claude-502/s/636559343959/scratchpad/calib"]; S=sys.path[2]+"/"
import integrated_loo as il, guardreach as G
for k in("k4","k1"):
    with contextlib.redirect_stdout(io.StringIO()): d=(G.ctx1(il) if k=="k1" else il.fit_context(G.T[k]))["data"]
    z=np.load(S+f"guardreach_{k}.npz"); tot=z["diff"].astype(float).sum(-1); C,N=tot.shape
    b=d.blookup.benchmark.astype(str).values; mo=d.mlookup.sort_values("model_idx").model.astype(str).values
    c=tot-tot.mean(1,keepdims=True); v=(c**2).mean(1); print(f"== {k} variance of the change by chain: total sd {np.sqrt(v.mean()):.2f}, share of the 3 largest chains {np.sort(v)[-3:].sum()/v.sum():.0%}",[(int(i) if i<24 or k=='k1' else int(i)+1,round(float(np.sqrt(v[i])),1)) for i in np.argsort(-v)[:4]])
    out=[]
    for nm in("theta","A","D","sigma_b","ceiling_d","noise_rho","noise_kappa","noise_tau"):
        if nm not in z.files: continue
        q=z[nm].astype(float); q=q.reshape(C,N,-1); x=q-q.mean(1,keepdims=True); sd=q.reshape(C*N,-1).std(0); sd[sd==0]=np.inf
        p=np.einsum("cn,cnj->cj",c,x)/N/sd; s=p.mean(0); se=p.std(0,ddof=1)/np.sqrt(C); t=s/np.where(se>0,se,np.inf); med=np.median(p,0)
        lab=(lambda i:mo[i//(q.shape[-1]//len(mo))]) if nm=="theta" else (lambda i:b[i//(q.shape[-1]//len(b))] if q.shape[-1]>=len(b) else "")
        # least-squares slope is outlier-proof only with trimmed chains: drop the 3 chains of largest variance
        keep=np.argsort(v)[:-3]; s3=p[keep].mean(0)
        o=np.argsort(-np.abs(s))[:4]
        print(f" {nm:11s} n {len(s):4d} beyond 3 se {(np.abs(t)>3).sum():3d} | without the 3 chains: max {np.abs(s3).max():.2f} |",[(lab(i)[:24],f"{s[i]:.2f}+-{se[i]:.2f}",f"w/o {s3[i]:.2f}") for i in o])
    if k=="k4":
        kq=z["noise_kappa"].reshape(-1); print(" kappa",np.quantile(kq,[.05,.5,.95]).round(3))
import pandas as pd
a=pd.read_csv("5_outputs/data20261215/canonical_humanmerge/all_models_capability.csv"); e=pd.read_csv("5_outputs/data20261215/canonical_humanmerge/all_models_eci.csv"); print(list(a.columns)[:6],list(e.columns)[:6])
m=a.merge(e,on="model"); cx=[x for x in m if x.lower() in("c_mean","mean_x","mean","capability_mean","c_median")]; cy=[x for x in m if x.lower() in("eci_mean","mean_y","eci_median")]; print(cx,cy)
if cx and cy: print("ECI points per unit of capability",np.polyfit(m[cx[0]],m[cy[0]],1)[0].round(2))
print("0.99 guard: share of all K=4 scores with a lower-effort sibling",)
