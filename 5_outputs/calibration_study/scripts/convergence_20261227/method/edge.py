"""Effect of the filter's edge guard NOISE_MIN_4V on healthy draws and at chain 24. edge.py VALUE"""
from lp import *
import multiaxis_eci.models.mirt as M, ctypes
val=float(sys.argv[1]); M.NOISE_MIN_4V=val; m,c,data,lin,tc=compiled(); n=c.n_dim
_P=ctypes.POINTER(ctypes.c_double); _cf=c.compiled_logp_func.ctypes; _ud=c.user_data
def lpg(x):
    x=np.ascontiguousarray(x,dtype=np.float64); g=np.zeros(n); lp=np.zeros(1); r=_cf(n,x.ctypes.data_as(_P),g.ctypes.data_as(_P),lp.ctypes.data_as(_P),_ud.ctypes.data_as(ctypes.c_void_p)); return (lp[0],g) if r==0 else (-np.inf,g*0)
q=np.load(O+"healthy.npz"); L=np.array([lpg(x)[0] for x in q["H"]]); d=L-q["L"]; print(f"guard {val}: compile {tc:.0f}s; healthy draws logp change mean {d.mean():.2f} sd {d.std():.2f} range {d.min():.1f} {d.max():.1f}")
x=q["X24"][-1]; j=int(q["jD"]); l0,g=lpg(x); print("  at chain 24: logp",round(l0),"grad norm",f"{np.linalg.norm(g):.3g}"); 
for st in (1e-6,1e-5,1e-4,1e-3,1e-2,1e-1): y=x.copy(); y[j]+=st; print("   D_z ARC-AGI +",st,round(lpg(y)[0]-l0,2),end=";")
print(); s=q["s"]
from scipy.sparse.linalg import LinearOperator,eigsh
for nm,z in (("chain 24",x),("healthy",q["H"][5])):
    h=1e-5; hv=lambda v: -s*(lpg(z+h*s*np.ravel(v))[1]-lpg(z-h*s*np.ravel(v))[1])/(2*h)
    try: print("  stiffest curvature",nm,[f"{w:.3g}" for w in np.sort(eigsh(LinearOperator((n,n),matvec=hv,dtype=float),k=3,which="LA",ncv=30,maxiter=6,tol=5e-2,return_eigenvectors=False))[::-1]])
    except Exception as e: print("  lanczos",nm,str(e)[:80])
# how far a healthy point must be pushed up in eta on ARC-AGI before the density gets jagged: |second difference| over a 1e-4 step
z=q["H"][5]; t=np.exp(z[int(q["jt"])]); r=[]
for sh in (0,2,4,6,8,10): 
    y=z.copy(); y[j]-=sh/t; f=[]
    for k in range(200): w=y.copy(); w[j]+=k*1e-4/t; f.append(lpg(w)[0])
    r.append((sh,round(float(np.abs(np.diff(f,2)).max()),4)))
print("  roughness along D of ARC-AGI (max |2nd difference| for eta steps of 1e-4), eta raised by:",r)
