"""Holds the compiled model; runs job_*.py files dropped here in one namespace (one process, one thread)."""
from lp import *
import time, traceback, glob, io, contextlib
import ctypes
m,c,data,lin,tc=compiled(); n=c.n_dim
_P=ctypes.POINTER(ctypes.c_double); _cf=c.compiled_logp_func.ctypes; _ud=c.user_data
def lpg(x):
    x=np.ascontiguousarray(x,dtype=np.float64); g=np.zeros(n); lp=np.zeros(1)
    r=_cf(n,x.ctypes.data_as(_P),g.ctypes.data_as(_P),lp.ctypes.data_as(_P),_ud.ctypes.data_as(ctypes.c_void_p)); return (lp[0],g) if r==0 else (-np.inf,g*0)
G=dict(globals()); open(O+"READY","w").write("ok")
t_last=time.time()
while time.time()-t_last<3*3600 and not os.path.exists(O+"STOP"):
    for j in sorted(glob.glob(O+"job_*.py")):
        if os.path.exists(j[:-3]+".out"): continue
        with open(j[:-3]+".tmp","w") as h, contextlib.redirect_stdout(h):
            t=time.time()
            try: exec(compile(open(j).read(),j,"exec"),G)
            except Exception: traceback.print_exc(file=h)
            print("job time",round(time.time()-t,1),"s")
        os.rename(j[:-3]+".tmp",j[:-3]+".out"); t_last=time.time()
    time.sleep(1)
