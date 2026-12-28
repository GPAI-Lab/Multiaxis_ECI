"""Is the tool's split into two halves a real gap? Aligned draws of all chains: position on the line between the halves, r-hat of loadings and abilities."""
import sys,itertools,json,warnings; warnings.filterwarnings("ignore")
import numpy as np, xarray as xr, arviz as az
DROP=[int(x) for x in sys.argv[3].split(",")] if len(sys.argv)>3 else []; T=sys.argv[1]; PM=np.array(list(itertools.permutations(range(4))))
z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
M=json.load(open(sys.argv[2]))["modes"]; ch={m["label"]:m["chains"] for m in M}
with xr.open_dataset(T,group="posterior") as p:
    n=p.sizes["draw"]; k=max(1,n//250); A=p["A"].isel(draw=slice(0,None,k)).transpose("chain","draw","bench","latent").values.astype(float); TH=p["theta"].isel(draw=slice(0,None,k)).transpose("chain","draw","model","latent").values.astype(float)
    names=[str(b) for b in p["bench"].values]
KEEP=[c for c in range(len(A)) if c not in DROP]; A=A[KEEP]; TH=TH[KEEP]; ch={l:[KEEP.index(c) for c in v] for l,v in ch.items()}
def perm(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; return PM[np.stack([c[...,q,range(4)] for q in PM],-2).sum(-1).argmax(-1)]
ref=A[0].mean(0)
for _ in range(3):                                      # one permutation per draw, to the common mean
    P=perm(A,ref); Aa=np.take_along_axis(A,P[:,:,None,:],-1); ref=Aa.mean((0,1))
Tt=np.take_along_axis(TH,P[:,:,None,:],-1)
print("draws whose axis order differs from their chain's usual one:",[int((P[c]!=np.median(P[c],0)).any(-1).sum()) for c in range(len(A))])
m={l:Aa[c].mean((0,1)) for l,c in ch.items()}; ls=list(m); a,b=m[ls[0]],m[ls[1]]
print("per-axis corr between the two halves",[round(float(np.corrcoef(a[:,i],b[:,i])[0,1]),3) for i in range(4)])
d=a-b; x=((Aa-(a+b)/2)*d).sum((-1,-2))/(d*d).sum()     # +0.5 = first half's mean, -0.5 = second's
print("position by chain (mean, 5-95%)"); o=np.argsort(x.mean(1))
for c in o: print(f"  {KEEP[c]:2d} {[l for l in ch if c in ch[l]][0]} {x[c].mean():+.2f} [{np.quantile(x[c],.05):+.2f}, {np.quantile(x[c],.95):+.2f}]")
print("within-chain sd",np.median(x.std(1)).round(3),"between",x.mean(1).std().round(3),"r-hat of the position",round(float(az.rhat(x)),3))
h=np.histogram(x.ravel(),bins=np.linspace(-2,2,21)); print("histogram",h[0])
def rh(v): 
    r=az.rhat(az.convert_to_dataset(v))["x"].values; return r
for nme,v in (("loadings",Aa),("abilities",Tt)):
    r=rh(v); print(nme,"r-hat by axis: median",np.median(r,0).round(3),"95%",np.quantile(r,.95,0).round(3),"max",r.max(0).round(2),"share > 1.05",(r>1.05).mean(0).round(3),"> 1.1",(r>1.1).mean(0).round(3))
sd=Tt.std((0,1)); print("abilities: difference between the halves in posterior sd, by axis: median",np.median(np.abs(Tt[ch[ls[0]]].mean((0,1))-Tt[ch[ls[1]]].mean((0,1)))/sd,0).round(3))
g=np.abs(a-b)/Aa.std((0,1)); 
for i in range(4): print("axis",i+1,"largest gaps in sd:",[(names[j][:24],round(float(a[j,i]),2),round(float(b[j,i]),2)) for j in g[:,i].argsort()[::-1][:5]])
