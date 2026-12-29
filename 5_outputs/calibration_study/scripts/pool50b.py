import sys,itertools,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,"2_model")
import numpy as np, xarray as xr, types
from multiaxis_eci.analysis.factors import mirt_factors_from_trace
N="../traces_backup/flagship_20261215_50sound.nc"; O=sys.argv[1]
p=xr.open_dataset(N,group="posterior"); keep=[c for c in range(50) if c!=24]
def f(sel):
    q=p.isel(chain=sel); A,t,tau=mirt_factors_from_trace(types.SimpleNamespace(posterior=q)); return A,t
A50,t50=f(list(range(50))); A49,t49=f(keep); print(A50.shape,t50.shape)
names=[str(x) for x in p.model.values]; b=[str(x) for x in p.bench.values]
c50=A50.reshape(50,1000,102,4); h50=t50.reshape(50,1000,951,4)
print("same relabelling of the 49 with or without chain 24:",[(float(np.abs(c50[keep][:,::50,:,k]-A49.reshape(49,1000,102,4)[:,::50,:,k]).max())) for k in range(4)])
ref=np.median(A49[::2],0); perms=list(itertools.permutations(range(4)))
def best(m):
    C=np.corrcoef(ref.T,m.T)[:4,4:]; q=max(perms,key=lambda q:sum(C[i,q[i]] for i in range(4))); return tuple(int(z) for z in q),np.diag(C).round(2).tolist(),[round(float(C[i,q[i]]),2) for i in range(4)]
for c in range(50):
    r=best(c50[c].mean(0))
    if c in(24,31,21) or r[0]!=(0,1,2,3): print("chain",c,"best perm",r[0],"in place",r[1],"after perm",r[2])
u,n=np.unique([best(c50[24,d])[0] for d in range(0,1000,10)],axis=0,return_counts=True); print("chain 24 draws' best perm",[(tuple(int(z) for z in u[i]),int(n[i])) for i in np.argsort(-n)[:5]])
s49=t49.std(0); m49=np.median(t49,0); m50=np.median(t50,0); z=(m50-m49)/s49
print("abilities: shift of the median / sd, max per axis",abs(z).max(0).round(3),"| sd ratio median",np.median(t50.std(0)/s49,0).round(3),"max",(t50.std(0)/s49).max(0).round(3))
tm=h50.mean(1); far=np.array([(np.abs(tm[c]-tm[[k for k in keep if k!=c]].mean(0))/s49).mean(0) for c in range(50)]).round(2)
print("mean |z| of a chain to the others: 24",far[24],"| 49: median",np.median(far[keep],0).round(2),"max",far[keep].max(0),"by",[keep[i] for i in far[keep].argmax(0)])
print("corr of chain 24's abilities with the 49's",[round(float(np.corrcoef(tm[24][:,k],tm[keep].mean(0)[:,k])[0,1]),3) for k in range(4)])
M50=np.median(A50,0); d=(M50-ref)/A49.std(0); print("loadings: max shift/sd per axis",abs(d).max(0).round(3))
def share(M): e=M**2; return e/e.sum(1,keepdims=True)
for k in range(4):
    a,c=[b[i] for i in np.argsort(-ref[:,k])[:5]],[b[i] for i in np.argsort(-M50[:,k])[:5]]; print("axis",k+1,"top5 49",a,"SAME" if a==c else c)
print("benchmarks whose dominant axis changes",[(b[i],int(ref[i].argmax())+1,int(M50[i].argmax())+1) for i in range(102) if ref[i].argmax()!=M50[i].argmax()])
print("largest ability shifts",[(names[j//4],j%4+1,round(float(z.flat[j]),2)) for j in np.argsort(-abs(z),axis=None)[:8]])
# chain 24 under the 49's bound: weights = exp(change of the log-likelihood)
import h5py
with h5py.File(N) as h, h5py.File("../traces_backup/flagship_20261215_min4v/full/5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc") as g:
    w=(h["log_likelihood/obs"][24].astype(float)-g["log_likelihood/obs"][0]).sum(1)
w=np.exp(w-w.max()); w/=w.sum(); print("reweighting to 4e-4: effective draws",round(1/(w**2).sum()),"of 1000")
q=np.tensordot(w,h50[24],1); sd=h50[24].std(0); dz=(q-h50[24].mean(0))/sd; print("ability means move by (chain sd): median",np.median(abs(dz)).round(3),"max",abs(dz).max().round(3))
qa=np.tensordot(w,c50[24],1); print("loading means: max",(abs(qa-c50[24].mean(0))/c50[24].std(0)).max().round(3))
