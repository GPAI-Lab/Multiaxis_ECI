t=time.time(); TIC=np.load(O+"tic.npy"); okc=[q for q in range(50) if q!=24]; LB=np.load(O+"lab.npy")
def describe(Xc,mt,v,k=7):   # direction v in whitened coords -> correlation of its score with each raw parameter, top ones
    return None
for ch in (5,20,34):
    Xc=load(ch,np.arange(0,1000)); _,Gc=grads(Xc); st=(520,620,720,820,920)
    tic=TIC[okc.index(ch)]; print(f"chain {ch}: state shares",np.bincount(LB[okc.index(ch)],minlength=3)/1000)
    for k,cf in {"default":(215,1e-5,2.),"n=500 g=1e-3":(500,1e-3,2.)}.items():
        mt=metric(Xc[:cf[0]],Gc[:cf[0]],cf[1],cf[2]); mu=Xc[H1].mean(0); U1,U2=uw(Xc[H1]-mu,mt),uw(Xc[H2]-mu,mt); _,_,Vt=np.linalg.svd(U1,full_matrices=False); s2=U2@Vt[:200].T; ls=np.sqrt(np.sort(s2.var(0))[::-1])
        f=lambda e: np.mean([run(Xc[i],mt,e,40,np.random.default_rng(i))[0] for i in st]); es=np.array([.02,.03,.045,.065]); a=np.array([f(e) for e in es]); e95,e80=[float(np.exp(np.interp(-q,-a,np.log(es)))) for q in (.95,.8)]
        print(f"  {k:14s} eps95 {e95:.3f} eps80 {e80:.3f} widest sd {ls[[0,1,2,5,20]].round(1).tolist()} leapfrogs {1.57*ls[0]/e95:.0f} / 6th {1.57*ls[5]/e95:.0f}  | at 0.80: {1.57*ls[0]/e80:.0f}",round(time.time()-t))
        if k=="default":
            for j in range(3):
                z_=s2[:,j]; z_=(z_-z_.mean())/z_.std(); Y=Xc[H2]; Y=(Y-Y.mean(0))/Y.std(0); r=(Y*z_[:,None]).mean(0); i=np.argsort(-abs(r))[:7]
                print("   direction",j+1,"sd",round(float(s2[:,j].std()),1),"corr with TIC1-4",[round(float(np.corrcoef(z_,tic[H2,q])[0,1]),2) for q in range(4)],"params",[(lab_(a_),round(float(r[a_]),2)) for a_ in i], "blocks",{v:int((abs(r[sl[v]])>.4).sum()) for v in names if (abs(r[sl[v]])>.4).sum()>0})
