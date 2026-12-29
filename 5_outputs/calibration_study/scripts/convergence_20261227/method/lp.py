"""logp+grad in nutpie's unconstrained space, and saved draws -> unconstrained."""
from build import *
import time, itertools
def compiled():
    import nutpie, numba, pymc as pm
    m,spec,data,floor_c,lin=model(); t=time.time(); c=nutpie.compile_pymc_model(m)
    f=c.logp_func if callable(c.logp_func) else None
    return m,c,data,lin,time.time()-t
def make_fn(c):
    import ctypes, numpy as np
    cf=c.compiled_logp_func.ctypes; ud=c.user_data; n=c.n_dim
    def f(x):
        x=np.ascontiguousarray(x,dtype=np.float64); g=np.zeros(n); lp=np.zeros(1)
        r=cf(n,x.ctypes.data,g.ctypes.data,lp.ctypes.data,ud.ctypes.data); return lp[0],g,r
    return f
def unconstrain(m,c,post_get,ch,dr):
    """value vector for one saved draw; uses pymc's own transforms in the model's value-variable order"""
    out=[]
    for rv in m.free_RVs: out.append(rv)
    return out
