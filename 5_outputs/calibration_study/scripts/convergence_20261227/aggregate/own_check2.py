import sys; sys.path.insert(0,"/private/tmp/claude-502/s/636559343959/scratchpad/conv_aggregate")
from common import *
lab=np.load(W+"lab.npy"); A=load("A"); i=bench.index("TriviaQA"); g=bench.index("GeoBench"); a=np.asarray(A[:,:,i],float); G=np.asarray(A[:,:,g],float)
for c in (16,17,25,39,41,45):
    k=list(chains).index(c); print(c,"agent's state by tenth",[int(np.bincount(x).argmax())+1 for x in np.array_split(lab[k],10)],"\n   TriviaQA axis2",a[k,:,1].reshape(10,-1).mean(1).round(2),"\n   TriviaQA axis3",a[k,:,2].reshape(10,-1).mean(1).round(2),"\n   GeoBench axis2/3",G[k,:,1].reshape(10,-1).mean(1).round(1),G[k,:,2].reshape(10,-1).mean(1).round(1))
