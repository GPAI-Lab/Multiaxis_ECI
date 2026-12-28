"""Block swap: exchange two axes for a set of old benchmarks and of old release nodes / unlinked models, everything else fixed. Change of log density (centred coordinates, volume-preserving)."""
t=time.time(); bi=np.asarray(data.bench_idx); mi=np.asarray(data.model_idx); perm_=np.load(O+"core.npz")["perm"]; LB=np.load(O+"lab.npy"); okc=[q for q in range(50) if q!=24]
nM=data.n_models; rest=np.setdiff1d(np.arange(nM),lin.row_idx); par=lin.node_parent; dt=np.asarray(lin.delta_dt); B_,C_=np.asarray(lin.B),np.asarray(lin.C)
didx=np.full(lin.n_nodes,-1); 
for i in range(lin.n_nodes):
    if par[i]>=0: didx[i]=int(np.flatnonzero((C_[i]!=0)&(C_[par[i]]==0))[0])
node_of=np.full(nM,-1); node_of[lin.row_idx]=lin.node_idx; grp_node=np.full(lin.n_groups,-1); grp_node[lin.offset_group]=lin.node_idx
g_=lambda x,v: x[sl[v]].reshape(shape[v]) if shape[v] else float(x[sl[v]][0])
def means(x):
    m_=g_(x,"effort_m"); v=g_(x,"effort_dir_z"); u=v/np.linalg.norm(v); sc=np.concatenate([m_,[0.]])[np.asarray(lin.offset_level)]
    if "token" in lin.effort_levels: sc=sc+g_(x,"effort_token_slope")*np.asarray(lin.offset_log2_tokens)
    return np.asarray(lin.offset_base,float)[:,None]*g_(x,"variant_base_mu")[None]+sc[:,None]*u[None]
def swap(x,pm,Sb,nodes,rows):       # pm: new axis order (raw axes) for the block
    y=x.copy(); lA=g_(x,"A_z_log__").copy(); lA[Sb]=lA[Sb][:,pm]; y[sl["A_z_log__"]]=lA.ravel()
    ts=g_(x,"theta_skew").copy(); nr=len(rest); r=np.isin(rest,rows); ts[:nr][r]=ts[:nr][r][:,pm]
    dr,sp,to=np.exp(g_(x,"lin_drift_log__")),np.exp(g_(x,"lin_spread_log__")),np.exp(g_(x,"lin_offset_sd_log__"))
    dl=dr*dt[:,None]+sp*np.sqrt(dt)[:,None]*g_(x,"lin_delta_z"); psi=B_@ts[nr:]+C_@dl; p2=psi.copy(); p2[nodes]=p2[nodes][:,pm]
    for i in range(lin.n_nodes):
        if par[i]<0: ts[nr+int(np.argmax(B_[i]))]=p2[i]
        else: dl[didx[i]]=p2[i]-p2[par[i]]
    y[sl["theta_skew"]]=ts.ravel(); y[sl["lin_delta_z"]]=((dl-dr*dt[:,None])/(sp*np.sqrt(dt)[:,None])).ravel()
    mn=means(x); oz=g_(x,"lin_offset_z"); of=mn+to*oz; gq=np.isin(grp_node,nodes); of[gq]=of[gq][:,pm]; y[sl["lin_offset_z"]]=((of-mn)/to).ravel(); return y
x=load(5,[999])[0]; ident=swap(x,[0,1,2,3],np.arange(5),np.arange(20),rest[:10]); print("identity check, max change",np.abs(ident-x).max())
core=["HellaSwag","WinoGrande","PIQA","OpenBookQA","ARC AI2","TriviaQA"]; 
date=np.asarray(lin.node_date)
def sets(S,th):
    Sb=np.array([bn.index(b) for b in S]); on=np.isin(bi,Sb); tot=np.bincount(mi,minlength=nM); k=np.bincount(mi[on],minlength=nM); rows=np.array([r for r in rest if k[r]/tot[r]>=th],int)
    nt=np.bincount(node_of[lin.row_idx],weights=tot[lin.row_idx],minlength=lin.n_nodes); nk=np.bincount(node_of[lin.row_idx],weights=k[lin.row_idx],minlength=lin.n_nodes); nodes=np.flatnonzero(nk/np.maximum(nt,1)>=th); return Sb,nodes,rows
import collections
cands={"core6":core,"core6+GSM8K":core+["GSM8K"],"core6+GSM8K+InterCode+MMLU":core+["GSM8K","InterCode-CTF","MMLU"],"TriviaQA only":["TriviaQA"]}
draws=[(5,999),(20,700),(34,600),(1,500),(10,800)]
for nm,S in cands.items():
    for th in (.2,.35,.5,.8):
        Sb,nodes,rows=sets(S,th); out=collections.defaultdict(list)
        for ch,dr_ in draws:
            x=load(ch,[dr_])[0]; l0=lpg(x)[0]; pr=perm_[ch,dr_]      # raw axis of aligned axis j
            for lbl,(a,b) in {"2-3":(1,2),"3-4":(2,3),"2-4":(1,3)}.items():
                pm=np.arange(4); pm[pr[a]],pm[pr[b]]=pr[b],pr[a]; l1=lpg(swap(x,pm,Sb,nodes,rows))[0]; out[lbl].append(round(l1-l0))
        print(nm,"min share",th,len(nodes),"nodes",len(rows),"single models",dict(out))
