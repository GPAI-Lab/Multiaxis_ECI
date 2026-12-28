import os; os.environ.setdefault("OMP_NUM_THREADS","2"); os.environ.setdefault("OPENBLAS_NUM_THREADS","2"); os.environ.setdefault("VECLIB_MAXIMUM_THREADS","2")
import sys, io, pickle, contextlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
R="./"
T=R+"../traces_backup/flagship_20261215_50chains.nc"; O=R+"5_outputs/data20261215/mirt_lineageprior_lineagebm/"
W="/private/tmp/claude-502/s/636559343959/scratchpad/conv_aggregate/"
sys.path.insert(0,R+"2_model"); sys.dont_write_bytecode=True
N=np.load(W+"names.npz"); bench=[str(x) for x in N["bench"]]; model=[str(x) for x in N["model"]]; chains=N["chains"]; ref=N["ref"]
load=lambda v,mm="r": np.load(W+v+".npy",mmap_mode=mm)
def get_data():
    f=W+"data.pkl"
    if not os.path.exists(f):
        import arviz as az, xarray as xr
        from pathlib import Path
        from multiaxis_eci.analysis import FitSpec
        with xr.open_dataset(T,group="posterior") as p: spec=FitSpec.from_trace(az.InferenceData(posterior=p.isel(draw=slice(0,1),chain=slice(0,1)).load()),Path(O+"trace_mirt_k4_lineageprior_lineagebm.nc"))
        with contextlib.redirect_stdout(io.StringIO()): d,fl,_=spec.load_data()
        pickle.dump((d,fl,spec.binomial_n(d),spec),open(f,"wb"))
    return pickle.load(open(f,"rb"))
def mc(x):
    """x (C,S,Q): pooled sd, MCSE of mean / median / q10 / q90 / q2.5 / q97.5 from the chains as replicates (in pooled-sd units), split r-hat, lag structure-free ESS."""
    C,S,Q=x.shape; x=np.asarray(x,np.float32); f=x.reshape(C*S,Q); sd=f.std(0); srt=np.sort(f,0); n=C*S
    cm=x.mean(1,dtype=np.float64); out={"sd":sd,"mean":cm.mean(0)}; out["mean_mcse"]=cm.std(0,ddof=1)/np.sqrt(C)/sd
    for p in (.025,.1,.5,.9,.975):
        q=srt[int(p*n)]; i=(x<=q).mean(1); e=i.std(0,ddof=1)/np.sqrt(C)
        lo=np.clip(((p-e)*n).astype(int),0,n-1); hi=np.clip(((p+e)*n).astype(int),0,n-1); j=np.arange(Q)
        out[f"q{p}"]=q; out[f"q{p}_mcse"]=(srt[hi,j]-srt[lo,j])/2/sd; out[f"q{p}_pmcse"]=e
    h=x[:,:S//2*2].reshape(2*C,S//2,Q); w=h.var(1,ddof=1).mean(0); b=h.mean(1).var(0,ddof=1); out["rhat"]=np.sqrt((w*(S//2-1)/(S//2)+b)/w)
    W=x.var(1,ddof=1).mean(0); out["ratio_B_W"]=cm.var(0,ddof=1)/W; out["ess"]=1/out["mean_mcse"]**2
    return out
