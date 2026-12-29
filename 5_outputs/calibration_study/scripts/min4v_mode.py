import numpy as np, xarray as xr, itertools
T="5_outputs/data20261215/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc"
R="../traces_backup/flagship_20261215_min4v/"
P={"all":T,"restart":R+"restart/"+T,"fresh":R+"fresh/"+T}
O={k:xr.open_dataset(p,group="posterior") for k,p in P.items()}
o=O["all"]; big=[v for v in o.data_vars if set(o[v].dims)-{"chain","draw"} and o[v].ndim==4]
print("4-d vars",[(v,o[v].shape) for v in big])
A=next(v for v in("A","a","loadings","discrimination","Lambda") if v in o) if any(v in o for v in("A","a","loadings","discrimination","Lambda")) else big[0]
print("loadings =",A,o[A].dims)
M={k:O[k][A].mean("draw").values for k in O}
def fix(x): return x if x.shape[1]>x.shape[2] else x.transpose(0,2,1)
M={k:fix(v) for k,v in M.items()}
def match(a,b):
    C=np.corrcoef(a.T,b.T)[:4,4:]; best=max(itertools.permutations(range(4)),key=lambda p:min(abs(C[i,p[i]]) for i in range(4)))
    return min(abs(C[i,best[i]]) for i in range(4)),np.mean([abs(C[i,best[i]]) for i in range(4)])
B=[1,2,4,5,6,7,9,10,11,13,15,16,17,18,19,20,21,22,23,25,26,27,28,29,32,33,34,35,36,37,38,39,40,41,45,47]; C=[0,3,8,12,14,30,42,43,44,46,48,49]
def med(k,c,grp): 
    r=[match(M[k][c],M["all"][g]) for g in grp if not(k=="all" and g==c)]; return np.round(np.median(r,0),2)
for k in("restart","fresh"): print(k,"lowest/mean axis corr with B",med(k,0,B),"C",med(k,0,C),"chain31",np.round(match(M[k][0],M["all"][31]),2))
print("chain 24 with B",med("all",24,B),"C",med("all",24,C)); print("a B chain with B",med("all",1,B),"with C",med("all",1,C)); print("a C chain with C",med("all",0,C))
for k in O:
    s=O[k]["sigma_b"]; d=[x for x in s.dims if x not in("chain","draw")][0]; n=[str(x) for x in s[d].values]
    i=[j for j,x in enumerate(n) if "ARC" in x]; q=s.mean("draw").values[:,i]
    if k=="all": q=np.delete(q,24,0); print(k,[n[j] for j in i],"sigma_b chain means min/med/max",q.min(0).round(3),np.median(q,0).round(3),q.max(0).round(3)); print("chain 24",s.mean("draw").values[24,i].round(3))
    else: print(k,q.round(3))
print("-----")
n=[str(x) for x in O["all"]["bench"].values] if "bench" in O["all"].coords else None
ref=M["all"][1]; keep=[c for c in range(50) if c!=24]
def al(a,b):
    K=np.corrcoef(a.T,b.T)[:4,4:]; p=max(itertools.permutations(range(4)),key=lambda p:min(abs(K[i,p[i]]) for i in range(4))); inv=[p.index(j) for j in range(4)]
    return a[:,inv]*np.sign([K[inv[j],j] for j in range(4)]),[abs(K[inv[j],j]).round(2) for j in range(4)]
G=np.stack([al(M["all"][c],ref)[0] for c in keep]); g=G.mean(0)
for k in("restart","fresh"):
    a,r=al(M[k][0],g); print(k,"per-axis corr with the 49's mean",r); 
    z=(a-g); 
    for j in range(4):
        i=np.argsort(-abs(z[:,j]))[:6]; print("  axis",j,[(n[t][:28] if n else t,round(float(g[t,j]),2),round(float(a[t,j]),2)) for t in i])
    print("  best match over the 49:",max((match(M[k][0],M["all"][c]) + (c,) for c in keep)))
    h=fix(O[k]["A"].values[0]); 
    print("  over time (5 blocks) per-axis corr with the 49's mean",[al(x.mean(0),g)[1] for x in np.array_split(h,5)])
# do sound chains ever go there, by blocks of 100 draws
a0=al(M["restart"][0],g)[0]; W=fix(O["all"]["A"].isel(chain=keep,draw=slice(None,None,10)).values.reshape(-1,102,4)).reshape(49,-1,102,4)
b=[(match(W[c,s:s+10].mean(0),a0)[0],keep[c],s*10) for c in range(49) for s in range(0,W.shape[1],10)]; b.sort(reverse=True); print("closest 100-draw stretches of the 49 to restart (lowest axis corr, chain, draw)",[(round(x,2),c,s) for x,c,s in b[:6]],"share >.8",np.mean([x[0]>.8 for x in b]).round(3))
