import numpy as np
def acf(y,maxlag=600):
    y=y-y.mean(); v=(y**2).mean(); n=y.shape[1]; f=np.fft.rfft(y,2*n,axis=1); g=np.fft.irfft(abs(f)**2,axis=1)[:,:maxlag]/(n-np.arange(maxlag)); return g.mean(0)/v
