"""PIT and LOO of the 2 Dec flagship with main's tool, variants' own offsets integrated or not."""
import os,sys,io,json,contextlib,warnings,time; warnings.filterwarnings("ignore")
os.environ.update(dict.fromkeys(("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"),"1"))
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
H=Path(__file__).resolve().parent; sys.path.insert(0,str(H/"2_model"))
T=Path(__import__("os").path.expanduser("~/")+"Documents/Recherche/Forecasting-pipeline/Multiaxis_ECI/5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc")
def job(a):
    c,n=a; import warnings; warnings.filterwarnings("ignore")
    from multiaxis_eci import integrated_pit as ip
    with contextlib.redirect_stdout(io.StringIO()):
        ctx=ip._il().fit_context(T); r=ip._one_chain(T,ctx,c,n)
    return c,r,ctx["data"].scores
if __name__=="__main__":
    n=int(sys.argv[1]); ch=[int(x) for x in sys.argv[2].split(",")]; t=time.time()
    with ProcessPoolExecutor(int(sys.argv[4]),mp_context=get_context("spawn")) as p: R=list(p.map(job,[(c,n) for c in ch]))
    np.savez_compressed(H/sys.argv[3],chains=ch,log_dens=np.stack([r[1][0] for r in R]),below=np.stack([r[1][1] for r in R]),done=R[0][1][2],scores=R[0][2]); print(sys.argv[3],"done",round(time.time()-t),"s",flush=True)
