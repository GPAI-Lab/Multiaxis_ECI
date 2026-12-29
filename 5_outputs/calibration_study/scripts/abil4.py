"""Abilities, new mode D (chains 4,5) against the flagship's mode D, axis by axis after matching; and gamma per mode."""
import xarray as xr,numpy as np,itertools
F=xr.open_dataset("5_outputs/data20261202/mirt_lineageprior_lineagebm/trace_mirt_k4_lineageprior_lineagebm.nc",group="posterior"); import glob
N=xr.open_dataset(glob.glob("/private/tmp/claude-502/s/636559343959/scratchpad/calib/alt4b/*/trace*.nc")[0],group="posterior")
f=F[["A","theta","sigma_b"]].isel(chain=[0,3,4,14,33],draw=slice(None,None,20)).load(); print("gamma/rho per chain",[(int(c),round(float(N.noise_gamma.sel(chain=c).mean()),3),round(float(N.noise_rho.sel(chain=c).mean()),3)) for c in N.chain.values])
def al(a,b):
    c=np.corrcoef(a.T,b.T)[:4,4:]; p=max(itertools.permutations(range(4)),key=lambda p:min(abs(c[i,p[i]]) for i in range(4))); return list(p),np.array([np.sign(c[i,p[i]]) for i in range(4)]),[round(abs(c[i,p[i]]),3) for i in range(4)]
def stack(ds,chs):
    r0=f.A.isel(chain=0).mean("draw").values; T=[];cc=[]
    for c in chs:
        q=ds.isel(chain=c); p,s,k=al(r0,q.A.mean("draw").values); T.append(q.theta.values[...,p]*s if q.theta.dims[-1]!="model" else None); cc.append(k)
    return np.concatenate(T),cc
A,ca=stack(f,range(5)); ci=[list(N.chain.values).index(c) for c in (4,5)]; B,cb=stack(N[["A","theta"]].load(),ci); print("loading match flagship chains",ca); print("loading match new chains",cb)
m,sd,m2,sd2=A.mean(0),A.std(0),B.mean(0),B.std(0); z=(m2-m)/sd
for k in range(4): print("axis",k,"corr",np.corrcoef(m[:,k],m2[:,k])[0,1].round(4),"median |shift|/sd",np.median(np.abs(z[:,k])).round(2),"95%",np.quantile(np.abs(z[:,k]),.95).round(2),"max",np.abs(z[:,k]).max().round(2),"sd ratio new/flag",np.median(sd2[:,k]/sd[:,k]).round(3))
names=F.model.values if "model" in F.coords else np.arange(len(m)); o=np.argsort(-np.abs(z).max(1))[:8]; print([(str(names[i]),int(np.abs(z[i]).argmax()),round(float(z[i][np.abs(z[i]).argmax()]),2)) for i in o])
