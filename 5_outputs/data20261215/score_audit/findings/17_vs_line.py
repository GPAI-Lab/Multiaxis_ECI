"""How far the latest frontier sits above the single straight line drawn through all reasoning-era records (the forecast's own convention), per axis."""
from lib import *
P=np.load('pred.npy'); d=pd.read_csv('meta.csv'); y=d.yr.values; fam=(d.base_model+'|'+d.publication_date).values; q3=lambda x:f"{np.median(x):+.2f} [{np.quantile(x,.1):+.2f},{np.quantile(x,.9):+.2f}]"
for k in range(4):
    c=(d[f'cov{k+1}']>=1).values&(d.regime=='reasoning').values&(y>=2024.69); M=np.median(P[:,:,k],0); sd=P[:,:,k].std(0); keep=[]
    for f in np.unique(np.char.add(d.organization.values.astype(str),d.publication_date.values.astype(str))[c]): i=np.where((np.char.add(d.organization.values.astype(str),d.publication_date.values.astype(str))==f)&c)[0]; keep.append(i[M[i].argmax()])
    keep=np.array(keep); keep=keep[np.argsort(y[keep])]; rec=[i for j,i in enumerate(keep) if (M[keep[:j]]>M[i]).sum()<2]; rec=np.array(rec)
    X=P[:,rec,k]; yy=y[rec]; w=1/np.maximum(sd[rec],.05)**2
    def wls(j,Y): xm=np.average(yy[j],weights=w[j]); xx=yy[j]-xm; b=(Y[:,j]*w[j]*xx).sum(1)/(w[j]*xx*xx).sum(); return b,(Y[:,j]*w[j]).sum(1)/w[j].sum()-b*xm
    allj=np.ones(len(yy),bool); b,a=wls(allj,X); l6=yy>2026.45; e=yy<2026.0; b0,a0=wls(e,X); q2=np.c_[np.ones(len(yy)),yy-2026,(yy-2026)**2]; W=np.sqrt(w); co=np.linalg.lstsq(q2*W[:,None],(X*W).T,rcond=None)[0]
    print(NAMES[k],len(rec),'records | line slope all',q3(b),'| pre-2026 slope',q3(b0),'| 2026 slope',q3(wls(~e,X)[0]),'| last-6-month records above the pre-2026 line by',q3((X[:,l6]-(a0[:,None]+b0[:,None]*yy[l6])).mean(1)),'sd | curvature',q3(co[2]))
