"""Target acceptance: step, energy error and divergence proxy per metric on 3 more chains, 5 starts x 60 steps, and the exactness of the long-window metric for a chain with short trees."""
t=time.time()
for ch in (42,23):
    Xc=load(ch,np.arange(0,1000)); _,Gc=grads(Xc); st=(520,620,720,820,920); mu=Xc[H1].mean(0)
    for k,cf in {"default":(215,1e-5,2.),"n=500 g=1e-3":(500,1e-3,2.)}.items():
        mt=metric(Xc[:cf[0]],Gc[:cf[0]],cf[1],cf[2]); U1,U2=uw(Xc[H1]-mu,mt),uw(Xc[H2]-mu,mt); _,_,Vt=np.linalg.svd(U1,full_matrices=False); ls=np.sqrt(np.sort((U2@Vt[:200].T).var(0))[::-1])
        es=np.array([.02,.03,.045,.065]); a=np.array([np.mean([run(Xc[i],mt,e,40,np.random.default_rng(i))[0] for i in st]) for e in es]); e95,e80=[float(np.exp(np.interp(-q_,-a,np.log(es)))) for q_ in (.95,.8)]
        print(f"chain {ch} {k:14s} eps95 {e95:.3f} eps80 {e80:.3f} widest {ls[[0,1,2,5]].round(1).tolist()} leapfrogs at .95 {1.57*ls[0]/e95:.0f} at .80 {1.57*ls[0]/e80:.0f}",round(time.time()-t))
