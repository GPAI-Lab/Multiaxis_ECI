"""Which quantities carry the largest pooled error, and how much of it is one chain."""
from common import *
res=pickle.load(open(W+"mc_error.pkl","rb")); d,fl,bn,_=get_data(); A=load("A"); th=load("theta"); nobs=np.bincount(np.asarray(d.model_idx),minlength=951)
def line(nm,r,x,j): 
    cm=x.mean(1); i=int(np.argmax(abs(cm-cm.mean()))); w=np.delete(cm,i); print(f"  {nm:44s} sd {r['sd'][j]:.2f} MCSE mean {r['mean_mcse'][j]:.3f} q10 {r['q0.1_mcse'][j]:.3f} q90 {r['q0.9_mcse'][j]:.3f} | furthest chain {chains[i]} at {(cm[i]-cm.mean())/r['sd'][j]:+.2f} sd; MCSE without it {w.std(ddof=1)/np.sqrt(48)/r['sd'][j]:.3f}")
for k in range(4):
    r=res[f"A{k+1}"]; print("loadings axis",k+1)
    for j in np.argsort(-np.maximum(r['q0.9_mcse'],r['q0.1_mcse']))[:4]: line(bench[j],r,np.asarray(A[:,:,j,k]),j)
    r=res[f"theta{k+1}"]; print("theta axis",k+1)
    for j in np.argsort(-np.maximum(r['q0.9_mcse'],r['q0.1_mcse']))[:4]: line(model[j]+f" ({nobs[j]} scores)",r,np.asarray(th[:,:,j,k]),j)
# who is the furthest chain, over all abilities
print("chain that is furthest from the pool (counts over abilities)")
for k in range(4):
    cm=np.asarray(th[:,::4,:,k]).mean(1); sd=res[f"theta{k+1}"]["sd"]; z=(cm-cm.mean(0))/sd; f=abs(z).argmax(0); c=np.bincount(f,minlength=49); o=np.argsort(-c)[:4]; print(" axis",k+1,{int(chains[i]):int(c[i]) for i in o},"| rms distance of each chain, top",{int(chains[i]):round(float(np.sqrt((z[i]**2).mean())),2) for i in np.argsort(-(z**2).mean(1))[:5]},"median",round(float(np.median(np.sqrt((z**2).mean(1)))),2))
    # share of the between-chain variance by chain
    v=(z**2).sum(1)/(z**2).sum(); print("   share of the between-chain variance: top chain",v.max().round(3),"(even = 0.020)")
import arviz as az
for k in range(4):
    ds=az.convert_to_dataset({"t":np.asarray(th[:,:,::4,k])}); r=np.asarray(az.rhat(ds)["t"]); e=np.asarray(az.ess(ds)["t"]); et=np.asarray(az.ess(ds,method="tail")["t"]); m=res[f"theta{k+1}"]["ess"][::4]
    print(f"axis {k+1}: arviz rank r-hat 50/95/max {np.quantile(r,[.5,.95,1]).round(3)}, share >1.1 {(r>1.1).mean():.2f}, >1.01 {(r>1.01).mean():.2f} | arviz bulk ESS min/med {e.min():.0f}/{np.median(e):.0f}, tail {et.min():.0f}/{np.median(et):.0f} | ESS from chain means min/med {m.min():.0f}/{np.median(m):.0f}")
