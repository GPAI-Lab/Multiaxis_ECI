"""Sub-groups inside the E family: gaps between their mean loadings, and how often chains pass from one to the other."""
import sys; src=open("/private/tmp/claude-502/s/636559343959/scratchpad/calib/halves_drop.py").read(); exec(src.split("m={l:Aa[c]")[0])
from scipy.cluster.hierarchy import linkage,fcluster
Zs=(Aa-Aa.mean((0,1)))/Aa.std((0,1)); f=Zs.reshape(len(Aa),Aa.shape[1],-1); cm=f.mean(1)
u,s,vt=np.linalg.svd(cm-cm.mean(0),full_matrices=False); print("share of between-chain variance on the first 6 directions",(s[:6]**2/(s**2).sum()).round(2))
pr=f@vt[:3].T                                            # every draw on the 3 main directions
for d in range(3): x=pr[...,d]; print("direction",d+1,"r-hat",round(float(az.rhat(x)),2),"within sd",x.std(1).mean().round(2),"between",x.mean(1).std().round(2))
g=fcluster(linkage(cm@vt[:5].T,"ward"),3,"maxclust"); G={int(k):[c for c in range(len(A)) if g[c]==k] for k in np.unique(g)}
L={k:Aa[v].mean((0,1)) for k,v in G.items()}; sd=Tt.std((0,1))
cen=np.stack([pr[v].mean((0,1)) for v in G.values()]); near=np.stack([((pr-c)**2).sum(-1) for c in cen],-1).argmin(-1)
for i,(k,v) in enumerate(G.items()): print("group",k,"chains",[KEEP[c] for c in v],"time spent near each group",[round(float((near[v]==j).mean()),2) for j in range(len(G))],"| changes of group per chain",np.mean([(np.diff(near[c])!=0).sum() for c in v]).round(1))
ks=list(G)
for i in ks:
    for j in ks:
        if i<j: print(i,j,"per-axis corr",[round(float(np.corrcoef(L[i][:,q],L[j][:,q])[0,1]),3) for q in range(4)],"abilities gap in posterior sd, median by axis",np.median(np.abs(Tt[G[i]].mean((0,1))-Tt[G[j]].mean((0,1)))/sd,0).round(2))
print("chain means on directions 1-2"); print([(KEEP[c],int(g[c]),round(float(pr[c,:,0].mean()),1),round(float(pr[c,:,1].mean()),1)) for c in range(len(A))])
k1,k2=max(ks,key=lambda k:pr[G[k]][...,0].mean()),min(ks,key=lambda k:pr[G[k]][...,0].mean())
for q in range(4):
    dd=np.abs(L[k1]-L[k2])[:,q]/Aa.std((0,1))[:,q]; print("axis",q+1,[(names[t][:22],round(float(L[k1][t,q]),2),round(float(L[k2][t,q]),2)) for t in dd.argsort()[::-1][:5]])
