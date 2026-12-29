import numpy as np
S="/private/tmp/claude-502/s/636559343959/scratchpad/calib/"
def exact(k,c):
    L=np.empty((100,0)); q=[np.load(f"{S}fx_{k}_{c}_{o}.npz",allow_pickle=True) for o in range(4)]; a=np.empty((100,q[0]["LD"].shape[1]))
    for o in range(4): a[o::4]=q[o]["LD"]
    return a[::2],q[0]
for k,s,fm in (("floorcens_gamma","sf_g_1","none:0.0"),("floorcens_gammashare","sf_gs_1","flat:0.8")):
    e,q=exact(k,1); z=np.load(S+s+".npz",allow_pickle=True); fo=list(z["forms"]); a=z["LD"][fo.index(fm)]; assert (q["model"]==z["model"]).all() and (q["benchmark"]==z["benchmark"]).all()
    ke=z["keep"]; cn=z["cens"]; _,g,c=np.unique(np.char.add(z["rel"].astype(str),np.char.add("|",z["benchmark"])),return_inverse=True,return_counts=True); m=c[g]>1; D=(a-e)
    hm=lambda x:-np.log(np.exp(-(x-x.max(0))).mean(0))+x.max(0)
    for t,w in (("lone",ke&~m&~cn),("grouped",ke&m&~cn),("censored",ke&cn)): print(k,fm,t,w.sum(),"per draw: mean diff",D[:,w].mean().round(4),"sd",D[:,w].std().round(3),"| sum of elpd: here",hm(a)[w].sum().round(1),"exact",hm(e)[w].sum().round(1),"| corr of elpd_i",np.corrcoef(hm(a)[w],hm(e)[w])[0,1].round(4))
