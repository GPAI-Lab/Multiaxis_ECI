from lib import *
P,maps=readings(); np.save(H+'pred.npy',P)
d=meta(); d.to_csv(H+'meta.csv',index=False)
print(d.isna().mean().round(2).to_dict()); print(d.open.value_counts(dropna=False).to_dict(), d.country.value_counts().head(5).to_dict(), d.regime.value_counts().to_dict())
for k in range(4):
    i=np.where(DOM==k)[0]; i=i[np.argsort(-SHARE[i,k])]; print(NAMES[k],len(i),'; '.join(f"{BENCH[j]} {SHARE[j,k]:.2f}/{AM[j,k]:.1f}" for j in i))
print('covered (>=1):',[(d[f'cov{k+1}']>=1).sum() for k in range(4)])
print('corr of P between axes',np.corrcoef(np.median(P,0).T).round(3))
cov=d[[f'cov{k}' for k in range(1,5)]].values>=1
for n,X in (('theta',TH),('pred',P)):
    M=np.median(X,0); sd=X.std(0); print(n,'median sd',np.median(sd,0).round(2),'covered',[np.median(sd[cov[:,k],k]).round(2) for k in range(4)])
    for k in range(4):
        o=[i for i in np.argsort(-M[:,k]) if cov[i,k]][:14]; print(' ',NAMES[k],'; '.join(f"{MODEL[i]} {M[i,k]:.2f}±{sd[i,k]:.2f}" for i in o))
