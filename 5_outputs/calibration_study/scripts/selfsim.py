"""Data simulated from the model itself (shared parameters of one posterior draw; abilities, variants' offsets and scores redrawn), then judged by
the same leave-one-out computation: what a perfect model would read. selfsim.py CHAIN DRAW,DRAW,... NREP"""
import sys,glob,time,os,numpy as np,xarray as xr; os.environ["VECLIB_MAXIMUM_THREADS"]="1"; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
sys.path[:0]=["2_model","4_diagnostics"]; import integrated_loo as il
from scipy.special import expit
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"; ch=int(sys.argv[1]); R=int(sys.argv[3])
def one(dr):
    ctx=il.fit_context(Path("5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")); ctx["floor_censor"]=True
    f=il.fit_arrays(xr.open_dataset(glob.glob(S+"alt4b/*/trace*.nc")[0],group="posterior").isel(draw=[dr]),[ch],ctx); d=f["data"]; rng=np.random.default_rng(dr); n=d.n_obs; N=f["n_items"]; b=d.bench_idx; mu0=np.empty(n); blocks=[]
    inch=np.zeros(d.n_models,bool); inch[np.asarray(f["lin"].row_idx)]=True
    for blk in il.block_priors(f):
        o=blk["obs"]; X,c0,P0,h,x0=(a[0] for a in il.with_own_offsets(f,blk)); B=blk["x0"].shape[1]; D=X.shape[1]; blocks.append(blk)
        if blk["skew"] is None: x=np.linalg.solve(P0,h)+np.linalg.solve(np.linalg.cholesky(P0).T,rng.normal(size=D))
        else:                                                       # skew-normal cells x the children's Gaussian: resampling
            xi,om,al=(q[0] for q in blk["skew"]); de=al/np.sqrt(1+al**2); u=xi+om*(de*np.abs(rng.normal(size=(20000,B)))+np.sqrt(1-de**2)*rng.normal(size=(20000,B)))
            lw=-.5*np.einsum("mk,kl,ml->m",u,P0[:B,:B],u)+u@h[:B]; w=np.exp(lw-lw.max()); x=np.empty(D); x[:B]=u[rng.choice(len(u),p=w/w.sum())]
            if D>B: Q=P0[B:,B:]; x[B:]=np.linalg.solve(Q,h[B:])+np.linalg.solve(np.linalg.cholesky(Q).T,rng.normal(size=D-B))
        mu0[o]=f["c"][o]+(f["ceil"][0,b[o]]-f["c"][o])*expit(X@x+c0)
    phi=f["phi"][0,b]; y=np.empty(n); k=np.zeros(n); cens=np.zeros(n,bool); zero1=np.zeros(n,bool); grp=np.zeros(n,bool)
    def draw(i,m,pr):
        m=np.clip(m,1e-9,1-1e-9); p=rng.beta(m*pr,(1-m)*pr); v=rng.binomial(int(N[i]),p)/N[i] if N[i]>0 else p
        if v<=f["c"][i]+1e-12 and f["c"][i]>0: v=f["c"][i]; cens[i]=N[i]>0
        zero1[i]=v<=0 or v>=1-1e-3; y[i]=v; k[i]=v*N[i]
    role=np.zeros(n,int)
    for rows,gaps in f["chains"]:
        grp[rows]=True; role[rows]=1; role[rows[1:-1]]=2; Rm=il.group_correlation(f["rho"],gaps)
        for t in range(len(rows)):
            q=rows[:t+1]; yy=y[q].copy(); yy[-1]=.5; _,ms,ps=il.noise_filter(mu0[q][None,None],phi[q][None],Rm[:,:t+1,:t+1],(f["c"][q],N[q],yy*N[q],np.clip(yy,0,1),np.clip(yy,1e-3,1-1e-3),cens[q])); draw(rows[t],float(ms[-1].ravel()[0]),float(ps[-1].ravel()[0]))
    for i in np.flatnonzero(~grp): draw(i,mu0[i],phi[i])
    import dataclasses
    g=dict(f); g["data"]=dataclasses.replace(d,scores=y.copy()); g["y"]=np.clip(y,1e-3,1-1e-3); g["k"]=k; g["cens"]=cens; g["S"]=R
    for q in ("A","theta","D","phi","rho","ceil","offset_z","offset_sd","psi","drift","spread","lam","R_inv"):
        if isinstance(g.get(q),np.ndarray) and g[q].shape[:1]==(1,): g[q]=np.repeat(g[q],R,0)
    if g.get("skew") is not None: g["skew"]=tuple(np.repeat(np.asarray(s),R,0) if np.asarray(s).shape[:1]==(1,) else s for s in g["skew"])
    t0=time.time(); lo,hi=np.zeros(n),np.zeros(n)
    for blk in il.block_priors(g):
        o=blk["obs"]; _,m,pr=il.correlated_block(g,blk,rng); m=np.clip(m,1e-9,1-1e-9); p=rng.beta(m*pr,(1-m)*pr); v=np.where(N[o]>0,rng.binomial(np.maximum(N[o],1).astype(int),p)/np.maximum(N[o],1),p); v=np.where((f["c"][o]>0)&(v<=f["c"][o]+1e-12),f["c"][o],v)
        lo[o]=(v<y[o]-1e-12).sum(0); hi[o]=(v<=y[o]+1e-12).sum(0)
    u=(lo+rng.uniform(size=n)*(hi-lo+1))/(R+1); return u,role,zero1,time.time()-t0
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex: Z=list(ex.map(one,[int(x) for x in sys.argv[2].split(",")]))
    from scipy.stats import norm
    u=np.concatenate([z[0] for z in Z]); r=np.concatenate([z[1] for z in Z]); e=np.concatenate([z[2] for z in Z]); print("seconds",[round(z[3]) for z in Z],"0/1 rows",e.sum()//len(Z)); np.savez(S+"selfsim.npz",u=u,role=r,zero1=e)
    def st(P): z=np.abs(norm.ppf(np.clip(P,1/1600,1-1/1600))); return f"n {len(P)} var {P.var():.4f} mean {P.mean():.3f} sd {np.sqrt((z**2).mean()):.2f} c50 {(z<.6745).mean():.3f} c90 {(z<1.645).mean():.3f} c98 {(z<2.326).mean():.3f}"
    print("all           ",st(u)); print("without 0/1   ",st(u[~e]))
    for q,l in enumerate(("lone","end of a group","between levels")): print(f"{l:14s}",st(u[(r==q)&~e]))
