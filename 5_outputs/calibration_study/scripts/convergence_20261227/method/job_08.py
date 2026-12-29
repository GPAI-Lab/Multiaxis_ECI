"""Which scores make chain 24's gradient explode: pointwise loglik differences along the stiffest direction, and release groups on ARC-AGI."""
x=X24[-1]; mdl=np.asarray(data.mlookup.sort_values("model_idx")["model"]) if "model_idx" in data.mlookup else None
gi=281; ms=[int(r) for r,g0 in zip(lin.row_idx,lin.offset_group) if g0==gi]; print("group 281 models",[mdl[q] for q in ms]); nd=lin.node_idx[list(lin.row_idx).index(ms[0])]; sib=[int(r) for r,k in zip(lin.row_idx,lin.node_idx) if k==nd]
i=bn.index("ARC-AGI"); th=post["theta"].isel(chain=24,draw=999).transpose("model","latent").values; Ai=post["A"].isel(chain=24,draw=999).transpose("bench","latent").values; Dd=post["D"].isel(chain=24,draw=999).values; cd=post["ceiling_d"].isel(chain=24,draw=999).values
print("ARC-AGI ceiling",cd[i])
for r in sib:
    for o in np.flatnonzero((mi==r)&(bi==i)): e=float(th[r]@Ai[i]-Dd[i]); print("  ",mdl[r],"score",float(np.asarray(data.scores)[o]).__round__(3),"eta",round(e,1))
# pointwise contributions: total over ARC-AGI via lp difference when D_z ARC-AGI moves
j=sl["D_z"].start+i
for st in (0,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1):
    y_=x.copy(); y_[j]+=st; print("D_z +",st,"logp change",round(lpg(y_)[0]-lpg(x)[0],2),end=" | ")
print()
# the same in a healthy chain when the block of ARC-AGI is pushed up in eta: gradient norm against the shift
x3=load(30,[999])[0]; j2=j
for sh in (0,-2,-4,-6,-8,-10,-12):
    y_=x3.copy(); y_[j2]+=sh/np.exp(x3[sl["tau_CD_log__"]][0]); l,g=lpg(y_); print("healthy chain, ARC-AGI eta shifted by",-sh,"logp",round(l),"|grad D_z ARC-AGI|",round(abs(g[j2]),1))
