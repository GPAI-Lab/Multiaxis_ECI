"""Is the new posterior wider, and does it now contain the old solutions?"""
exec(open("/private/tmp/claude-502/s/636559343959/scratchpad/calib/mob.py").read().split("def pos(a)")[0])
def onto(a,ref):
    c=np.einsum("...bi,bj->...ij",z(a),z(ref))/a.shape[-2]; s=np.stack([c[...,p,range(4)].sum(-1) for p in PM],-1); b=PM[s.argmax(-1)]
    return np.take_along_axis(a,b[...,None,:],-1)
sh=lambda a:a/a.sum(-1,keepdims=True)
for k,ch in (("old noise, data 2 Dec",m["E"]),("old noise, data 2 Dec",m["D"]),("rho^gap+gamma, data 2 Dec",[0,1,2,3,8,9]),("adopted noise, data 15 Dec",range(10))):
    a=onto(X[k][list(ch)],C["D"] if ch==m["D"] else C["E"]); w=a.std(1).mean(); f=a.reshape(-1,*a.shape[2:]); lo,hi=np.quantile(f,[.025,.975],0)
    out={s:round(float(((onto(C[s],C["E"] if ch!=m["D"] else C["D"])>=lo)&(onto(C[s],C["E"] if ch!=m["D"] else C["D"])<=hi)).mean()),2) for s in C}
    print(f"{k:30s} chains {len(list(ch)):2d} | loading sd inside a chain {w:.3f} | all chains {f.std(0).mean():.3f} | share of loadings of each old solution inside the 95% interval",out)
