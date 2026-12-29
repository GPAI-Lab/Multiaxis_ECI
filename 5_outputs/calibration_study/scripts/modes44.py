"""Do the chains agree? Same matching as the mode tool, on the whole trace and on pieces of it."""
import itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, zarr
from scipy.optimize import linear_sum_assignment
D="5_outputs/data20261215/mirt_lineageprior_lineagebm/"
with xr.open_dataset(D+"trace_mirt_k4_lineageprior_lineagebm.nc",group="posterior") as p:
    A=p["A"].transpose("chain","draw","bench","latent").values; b=[str(x) for x in p["bench"].values]
print(A.shape)
def m(x,y):
    r=np.abs(np.corrcoef(x.T,y.T)[:4,4:]); i,j=linear_sum_assignment(-r); return r[i,j].min()
def tab(M):
    C=len(M); R=np.eye(C)
    for i,j in itertools.combinations(range(C),2): R[i,j]=R[j,i]=m(M[i],M[j])
    return R.round(2)
n=A.shape[1]
print("whole trace"); print(tab(A.mean(1)))
print("last fifth"); print(tab(A[:,-n//5:].mean(1)))
q=[A[:,k*n//5:(k+1)*n//5].mean(1) for k in range(5)]
print("same chain, each fifth against the whole-chain mean")
for c in range(10): print(c,[round(float(m(q[k][c],A[c].mean(0))),2) for k in range(5)],"per axis, last vs first fifth",[round(float(np.corrcoef(q[0][c][:,k],q[4][c][:,k])[0,1]),2) for k in range(4)])
g=zarr.open_group(D+"live_draws.zarr",mode="r")["posterior"]["A"]
L=[np.asarray(g[c,1600:2000:8]).mean(0) for c in range(10)]
print("live store chain vs trace chain, last fifth"); print(np.array([[m(L[i],A[j,-n//5:].mean(0)) for j in range(10)] for i in range(10)]).round(2))
