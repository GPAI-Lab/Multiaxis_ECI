"""Independent check: is TriviaQA's place bimodal, and do chains leave it one way? Label-free: the TriviaQA loading vector is
compared to reference benchmarks of each axis through cosine similarity of loading rows (no axis alignment needed)."""
import h5py, numpy as np
T="../traces_backup/flagship_20261215_50chains.nc"
f=h5py.File(T); b=[x.decode() if isinstance(x,bytes) else x for x in f["posterior/bench"][...]]
A=f["posterior/A"][:,::10].astype(float); ch=np.delete(np.arange(50),24); A=A[ch]
U=A/np.linalg.norm(A,axis=-1,keepdims=True)
def cos(x,y): return (U[:,:,b.index(x)]*U[:,:,b.index(y)]).sum(-1)
for x in ["TriviaQA","OpenBookQA","ARC AI2","GSM8K"]:
    for y in ["SimpleQA Verified","SWE-Bench Verified","HellaSwag","VPCT","GPQA Diamond"]:
        if x in b and y in b and x!=y:
            c=cos(x,y); print(f"{x:12s} vs {y:20s} hist of cosine",np.histogram(c,np.linspace(0,1,11))[0], "chain mean sd",c.mean(1).std().round(2),"within",c.std(1).mean().round(2))
if "TriviaQA" in b:
    y=max((n for n in b if n!="TriviaQA"),key=lambda n:cos("TriviaQA",n).mean(1).std()); c=cos("TriviaQA",y); print("most chain-dependent partner:",y); print(np.histogram(c,np.linspace(0,1,11))[0])
    lab=(c.reshape(49,10,10).mean(2)>np.median([c.min(),c.max()])).astype(int); print("first block",lab[:,0].sum(),"last block",lab[:,-1].sum()); 
    for k,r in zip(ch,lab):
        if 0<r.sum()<10: print(k,"".join(map(str,r)))
