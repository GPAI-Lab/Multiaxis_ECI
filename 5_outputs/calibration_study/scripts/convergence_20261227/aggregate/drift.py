"""Do chain means drift inside the kept draws? Second minus first half, 49 paired differences; joint test by flipping the sign of whole chains (valid if stationary: a reversible chain's halves are exchangeable)."""
from common import *
th=load("theta"); A=load("A"); D=load("D"); lp=np.load(W+"stats.npz")["logp"]; g=np.load(W+"glob.npz"); d,fl,bn,_=get_data(); mi,bi=np.asarray(d.model_idx)[::9],np.asarray(d.bench_idx)[::9]
rng=np.random.default_rng(0); F=rng.choice([-1,1],(2000,49))
def test(n,x,cuts=((slice(0,500),slice(500,1000)),(slice(0,200),slice(800,1000)))):
    x=x.reshape(49,1000,-1); sd=np.sqrt(np.mean(x[:,::5].var((1)),0)+x[:,::5].mean(1).var(0)); out=[]
    for a,b in cuts:
        z=(x[:,b].mean(1)-x[:,a].mean(1))/sd; m=z.mean(0); se=z.std(0,ddof=1)/7; T=m/se; stat=(m**2).mean(); perm=((F@z/49)**2).mean(1); p=(1+(perm>=stat).sum())/2001
        out.append(f"rms shift {np.sqrt(stat):.3f} sd (expected without drift {np.sqrt(perm.mean()):.3f}), max {abs(m).max():.2f}, |t|>2: {(abs(T)>2).mean():.1%}, p {p:.3f}")
    print(f"{n:26s} halves: {out[0]} | last vs first fifth: {out[1]}",flush=True)
for k in range(4): test(f"theta axis {k+1}",np.asarray(th[:,:,::3,k],np.float32))
for k in range(4): test(f"loadings axis {k+1}",np.asarray(A[...,k]))
test("difficulties",np.asarray(D)); test("sigma_b",np.asarray(load("sigma_b")))
test("linear predictors",np.einsum("cdnk,cdnk->cdn",np.asarray(th[:,:,mi]),A[:,:,bi])-D[:,:,bi])
test("log posterior",lp); 
for v in ("noise_rho","noise_kappa","noise_tau","tau_CD"): test(v,g[v])
print("log posterior by fifth, mean over chains",lp.reshape(49,5,200).mean((0,2)).round(1),"se",(lp.reshape(49,5,200).mean(2).std(0,ddof=1)/7).round(1))
