"""State sequence of every chain that changes state, and the direction of the changes (one draw-level check on raw loadings)."""
from common import *
Z=np.load(W+"slow.npy")[...,:4]; Z=Z/Z.std((0,1)); A=load("A"); lab=np.load(W+"lab.npy")
j=[bench.index(b) for b in ("TriviaQA","OpenBookQA","ARC AI2","GSM8K","HellaSwag","MMLU","WinoGrande","PIQA")]
B=20; S=Z.reshape(49,50,20,4).mean(2)
for c in range(49):
    if len(set(lab[c]))>1: print(f"chain {chains[c]:2d} ","".join("123R"[v] for v in lab[c]))
print("\nmean loadings by state (axis1,axis2,axis3,axis4)")
L=np.repeat(lab,10,axis=1)
for i,b in zip(j,("TriviaQA","OpenBookQA","ARC AI2","GSM8K","HellaSwag","MMLU","WinoGrande","PIQA")): print(f"  {b:12s}",{n:np.asarray(A[:,:,i])[L==s].mean(0).round(2).tolist() for s,n in enumerate(("S1","S2","S3","R31"))})
M=[np.asarray(A)[L==s].mean(0) for s in range(4)]
sd=np.asarray(A).reshape(-1,102,4).std(0)
for a,b in ((0,1),(0,2),(1,2),(0,3)): print("states",a+1,b+1,"loading correlation per axis",[round(float(np.corrcoef(M[a][:,k],M[b][:,k])[0,1]),3) for k in range(4)],"benchmarks whose loading differs by > 1 sd:",[bench[i] for i in np.flatnonzero((abs(M[a]-M[b])/sd).max(1)>1)])
