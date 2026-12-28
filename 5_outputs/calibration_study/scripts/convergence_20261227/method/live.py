import zarr,numpy as np,sys
B="../traces_backup/flagship_20261215_fix24/%s/5_outputs/data20261215/mirt_lineageprior_lineagebm/live_draws.zarr"
for r in ("restart","fresh"):
    g=zarr.open_group(B%r,mode="r"); w=g["warmup_sample_stats"]
    lp=np.asarray(w["logp"][0],float); k=int(np.isfinite(lp).sum() and np.flatnonzero(np.isfinite(lp)&(lp!=0)).max()+1); print(r,"groups",sorted(g.group_keys()),"warm-up rows written",k)
    st,nn,ac,dv=[np.asarray(w[v][0],float)[:k] for v in ("step_size","n_steps","mean_tree_accept","diverging")]
    i=sorted(set([0,1,2,3,5,10,20,30,50,75,100,150,200,300,400,500,600,700,800,1000,1200,1500,1800,k-1])&set(range(k)))
    for q in i: print(f"  it {q:5d} logp {lp[q]:12.0f} step {st[q]:.5f} steps {nn[q]:.0f} accept {ac[q]:.3f}")
    print("  divergences",dv.sum(),"leapfrogs",nn.sum())
