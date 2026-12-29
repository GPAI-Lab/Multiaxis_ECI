"""Three metastable states (+ the region of chain 31): occupancy, dwell, transitions, and the occupancy the transition rates imply."""
from common import *
Z=np.load(W+"slow.npy")[...,:4]; Z=Z/Z.std((0,1)); B=10; S=Z.reshape(49,1000//B,B,4).mean(2)     # 20-step blocks
CEN=np.array([[-.7,-.5],[.1,1.9],[1.75,-.7]]); dist=np.linalg.norm(S[...,None,:2]-CEN,axis=-1); core=np.where(dist.min(-1)<.75,dist.argmin(-1),-1); r31=S[...,2]>2.2; core[r31]=3
print("blocks inside a core",(core>=0).mean().round(3))
lab=core.copy()   # milestoning: a block between cores keeps the last core visited
for c in range(49):
    v=lab[c]; f=np.flatnonzero(v>=0); v[:f[0]]=v[f[0]]
    for i in range(1,len(v)):
        if v[i]<0: v[i]=v[i-1]
np.save(W+"lab.npy",lab); G=4; name=["S1","S2","S3","R31"]
occ=np.stack([(lab==s).mean(1) for s in range(G)],1); rng=np.random.default_rng(0)
bo=np.array([occ[rng.integers(0,49,49)].mean(0) for _ in range(4000)])
print("occupancy",dict(zip(name,occ.mean(0).round(3))),"80% interval over chains",[tuple(np.quantile(bo[:,s],[.1,.9]).round(2)) for s in range(G)],"95%",[tuple(np.quantile(bo[:,s],[.025,.975]).round(2)) for s in range(G)])
print("chains with >90% of time in one state",[(occ[:,s]>.9).sum() for s in range(G)],"chains touching two or more",int(((occ>0).sum(1)>1).sum()))
print("chains by main state",{name[s]:chains[occ.argmax(1)==s].tolist() for s in range(G)})
tr=np.zeros((49,G,G)); 
for c in range(49):
    for a,b in zip(lab[c][:-1],lab[c][1:]): tr[c,a,b]+=1
N_=tr.sum(0); print("changes of state, all chains:"); print(pd.DataFrame((N_-np.diag(np.diag(N_))).astype(int),index=name,columns=name).to_string()); print("per chain",(tr.sum((1,2))-np.trace(tr,axis1=1,axis2=2)).astype(int).tolist())
dw=[2*B*N_[s].sum()/max(1,(N_[s].sum()-N_[s,s])) for s in range(G)]; print("mean stay, steps",dict(zip(name,np.round(dw))))
def stat(M,rev=True):
    M=M[:3,:3]+0.; 
    if rev: M=(M+M.T)*0+M
    P=M/M.sum(1,keepdims=True); w,v=np.linalg.eig(P.T); p=np.real(v[:,np.argmax(np.real(w))]); return p/p.sum(),np.sort(np.real(w))[::-1]
p,w=stat(N_); print("occupancy implied by the transition rates (S1,S2,S3)",p.round(3),"| relaxation times, steps",(-2*B/np.log(w[1:])).round())
bs=[]; 
for _ in range(4000):
    M=tr[rng.integers(0,49,49)].sum(0)[:3,:3]+1e-9
    try: q,ww=stat(M); bs.append(np.r_[q,-2*B/np.log(np.clip(ww[1:],1e-6,1-1e-9))])
    except Exception: pass
bs=np.array(bs); print("  80% interval over chains",[tuple(np.quantile(bs[:,s],[.1,.9]).round(2)) for s in range(3)],"relaxation",[tuple(np.quantile(bs[:,s],[.1,.9]).round()) for s in (3,4)])
print("occupancy by fifth of the kept draws:"); print(pd.DataFrame([[(lab[:,i*20:(i+1)*20]==s).mean() for s in range(G)] for i in range(5)],columns=name).round(3).to_string())
print("state of the first kept block",np.bincount(lab[:,0],minlength=4),"last",np.bincount(lab[:,-1],minlength=4)); print("occupancy by seed"); print(pd.DataFrame([occ[chains//10==s].mean(0) for s in range(5)],columns=name).round(2).to_string())
lp=np.load(W+"stats.npz")["logp"].reshape(49,100,10).mean(2); print("log posterior by state",[round(float(lp[lab==s].mean()),1) for s in range(G)])
