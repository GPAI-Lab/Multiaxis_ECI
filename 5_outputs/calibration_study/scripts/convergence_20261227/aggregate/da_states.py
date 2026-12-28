"""The 8 chains started in solutions D and A (not in the 49): which state they are in, block by block, on the same projection."""
from common import *
import glob, itertools, xarray as xr
exec(open(W+"slow.py").read().split("rng=np.random.default_rng(0); held")[0].split("print(\"PCA")[0].replace('C=np.einsum','mu0,sd0=X0.mean((0,1)),X0.std((0,1)); C=np.einsum').replace("X=(X-X.mean((0,1)))/X.std((0,1))","X0=X.copy(); X=(X-X.mean((0,1)))/X.std((0,1))"))
nPC=30; Y=(X@V[:,:nPC])/np.sqrt(w[:nPC])
src=open(W+"slow.py").read(); exec(src[src.index("def tica"):src.index("def times")]); l,U=tica(Y,100); Z=Y@U[:,:4]; sg=np.sign((Z**3).mean((0,1))); sc=(Z*sg).std((0,1))
def project(Aal,Dd): x=(np.concatenate([Aal.reshape(*Aal.shape[:2],-1),Dd],-1)-mu0)/sd0; return ((x@V[:,:nPC])/np.sqrt(w[:nPC])@U[:,:4])*sg/sc
np.savez(W+"proj.npz",mu0=mu0,sd0=sd0,V=V[:,:nPC],w=w[:nPC],U=U[:,:4],sg=sg,sc=sc)
P=np.array(list(itertools.permutations(range(4)))); z=lambda a:(a-a.mean(-2,keepdims=True))/a.std(-2,keepdims=True)
CEN=np.array([[-.7,-.5],[.1,1.9],[1.75,-.7]]); OA=[]
for f in sorted(glob.glob(R+"../traces_backup/flagship_20261215_DAtest/start*/**/trace_mirt_k4*.nc",recursive=True)):
    with xr.open_dataset(f,group="posterior") as p:
        a=p["A"].transpose("chain","draw","bench","latent").values; dd=p["D"].values; b=[str(x) for x in p["bench"].values]; assert b==bench
    c=np.einsum("bi,cdbj->cdij",z(ref),z(a))/102; s=np.stack([c[...,range(4),q].sum(-1) for q in P],-1); pm=P[s.argmax(-1)]; a=np.take_along_axis(a,pm[:,:,None,:],-1)
    z_=project(a,dd); n=a.shape[1]//10; S=z_[:,:n*10].reshape(len(a),n,10,4).mean(2); q=np.linalg.norm(S[...,None,:2]-CEN,axis=-1); v=np.where(q.min(-1)<.75,q.argmin(-1)+1,0); v[S[...,2]>2.2]=4
    for i in range(len(a)): print(f.split("DAtest/")[1][:7],"chain",i,a.shape[:2],"".join(".123R"[k] for k in v[i]),"TriviaQA axis2/axis3 first,last fifth",a[i,:a.shape[1]//5,bench.index("TriviaQA")].mean(0)[1:3].round(2),a[i,-a.shape[1]//5:,bench.index("TriviaQA")].mean(0)[1:3].round(2))
