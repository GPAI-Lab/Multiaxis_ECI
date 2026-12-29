from lp import *
t=time.time(); m,c,data,lin,tc=compiled(); print("compile",round(tc),"total",round(time.time()-t)); print("dim",c.n_dim)
print([ (v.name) for v in m.value_vars]); 
import inspect; print(type(c.compiled_logp_func), c.compiled_logp_func._sig if hasattr(c.compiled_logp_func,"_sig") else "")
x0=c.initial_point_func(1); f=make_fn(c); print(x0.shape); 
for _ in range(3): t=time.time(); l,g,r=f(x0); print(l,np.abs(g).max(),r,round((time.time()-t)*1e3,2),"ms")
