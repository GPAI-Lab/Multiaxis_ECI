"""Slow components 1-3: shape, crossings, decay time by exponential fit, and whether occupancy agrees with the transition rates."""
from common import *
from scipy.optimize import curve_fit
Z=np.load(W+"slow.npy")
from slow_acf import acf
for i in range(3):
    z=Z[...,i]; z=z/z.std(); s=z.reshape(49,50,20).mean(2)   # blocks of 40 steps
    h,e=np.histogram(z,bins=np.linspace(-4,4,33)); print(f"\ncomponent {i+1}: histogram (-4..4)", (h/h.sum()*100).round(1).tolist())
    h,e=np.histogram(s,bins=np.linspace(-4,4,33)); print("   blocks of 40 steps          ", (h/h.sum()*100).round(1).tolist())
    r=acf(z,900); lag=np.arange(900)*2
    boot=[]; rng=np.random.default_rng(0)
    def fit(r):
        m=(lag>=200)&(lag<=1200); p,_=curve_fit(lambda t,a,T:a*np.exp(-t/T),lag[m],r[m],p0=(.8,2000),bounds=([0,50],[1,1e5])); return p
    a,Tm=fit(r)
    for b in range(200):
        q=rng.integers(0,49,49)
        try: boot.append(fit(acf(z[q],900)))
        except Exception: pass
    boot=np.array(boot); print(f"   autocorrelation ~ {a:.2f} exp(-t/{Tm:.0f} steps); time constant 80% interval over chains [{np.quantile(boot[:,1],.1):.0f}, {np.quantile(boot[:,1],.9):.0f}]; rho at 400,800,1200,1600 steps",r[[200,400,600,800]].round(2))
    print("   chain means sorted",np.sort(z.mean(1)).round(1).tolist())
