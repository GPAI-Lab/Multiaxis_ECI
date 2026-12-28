"""Lag of open-weights behind closed, and of Chinese behind US, per axis: model-based (both readings) over the last 12 months.
For each follower release of the last 12 months that is in the follower's top two at its date: months since the leader's 2nd best first reached its level (per draw)."""
from lib import *
P=np.load('pred.npy'); d=pd.read_csv('meta.csv'); d['date']=pd.to_datetime(d.date); cov=d[[f'cov{k}' for k in range(1,5)]].values>=1
today=pd.Timestamp('2026-12-15'); t=(d.date-pd.Timestamp('2020-01-01')).dt.days.values/30.4375; T0=(today-pd.Timestamp('2020-01-01')).days/30.4375
fam=(d.base_model.astype(str)+'|'+d.publication_date.astype(str)).values
def lag(X,k,lead,fol,mincov=1.0,months=12,verbose=False):
    c=d[f'cov{k+1}'].values>=mincov; M=np.median(X[:,:,k],0)
    # one effort per family: best median
    keep=np.zeros(len(d),bool)
    for f in np.unique(fam[c]): i=np.where((fam==f)&c)[0]; keep[i[M[i].argmax()]]=True
    L=np.where(keep&lead)[0]; Fo=np.where(keep&fol)[0]; L=L[np.argsort(t[L])]; Fo=Fo[np.argsort(t[Fo])]
    # follower frontier points: top two at release by median
    pts=[i for j,i in enumerate(Fo) if t[i]>T0-months and (M[Fo[:j]]>=M[i]).sum()<2 and (M[Fo][(t[Fo]==t[i])]>M[i]).sum()<2]
    XL=X[:,L,k]; run2=np.stack([np.sort(XL[:,:j+1],1)[:,-2] if j>0 else np.full(len(X),-np.inf) for j in range(len(L))],1)
    out=[]
    for i in pts:
        hit=run2>=X[:,i,[k]]; h=hit.argmax(1); dt=np.where(hit.any(1),t[i]-t[L][h],T0*0+(t[i]-T0)); out.append(dt)
    out=np.array(out)
    # average day: month grid over the last 12 months
    g=np.arange(T0-months+.5,T0,1.); FX=X[:,Fo,k]; dd=[]
    for x in g:
        j=t[Fo]<=x; 
        if j.sum()<2: dd.append(np.full(len(X),np.nan)); continue
        f2=np.sort(FX[:,j],1)[:,-2]; hit=run2>=f2[:,None]; h=hit.argmax(1); dd.append(np.where(hit.any(1),x-t[L][h],0))
    dd=np.array(dd); gap=run2[:,-1]-np.sort(FX,1)[:,-2]
    return out,np.nanmean(dd,0),gap,[d.model[i] for i in pts],len(L),len(Fo)
def fm(x): return f"{np.median(x):.1f} [{np.quantile(x,.1):.1f}, {np.quantile(x,.9):.1f}]"
rows=[]; G=dict(openness=((d.open=='closed').values,(d.open=='open').values),country=((d.country=='US').values,(d.country=='CN').values))
for g,(L,Fo) in G.items():
    for n,X in (('pred',P),('theta',TH)):
        av=[]
        for k in range(4):
            o,a,gap,nm,nl,nf=lag(X,k,L,Fo); av.append((o.mean(0) if len(o) else a*np.nan,a,gap))
            rows.append((g,n,NAMES[k],fm(o.mean(0)) if len(o) else '-',fm(a),fm(gap),len(nm),nl,nf)); 
            if n=='pred': print(g,NAMES[k],nm)
            # chain check
            cm=[a[CH==c].mean() for c in np.unique(CH)]; rows[-1]+= (f"{np.min(cm):.1f}-{np.max(cm):.1f}",)
        for i,j in ((2,0),(1,0),(3,0),(2,1)): rows.append((g,n,f'diff {NAMES[i]} - {NAMES[j]}',fm(av[i][0]-av[j][0]),fm(av[i][1]-av[j][1]),'P>0 avg day %.2f'%(av[i][1]>av[j][1]).mean(),'','','',''))
r=pd.DataFrame(rows,columns=['cut','reading','axis','lag at frontier points','lag avg day','gap today (sd)','points','leaders','followers','chain range avg day']); r.to_csv('03_gap_axis.csv',index=False); print(r.to_string())
