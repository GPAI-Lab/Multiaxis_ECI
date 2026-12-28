import sys; sys.path.insert(0,"/private/tmp/claude-502/s/636559343959/scratchpad/conv_aggregate")
from common import *
A=load("A"); lab=np.load(W+"lab.npy"); L=np.repeat(lab,10,axis=1)
for b in ("TriviaQA","GSM8K","OpenBookQA","ARC AI2","SimpleQA Verified","GeoBench","VPCT","GPQA Diamond"):
    if b in bench:
        a=np.asarray(A[:,:,bench.index(b)],float); print(f"{b:20s}",*["state%d"%(s+1)+str(np.median(a[L==s],0).round(2)) for s in range(3)])
