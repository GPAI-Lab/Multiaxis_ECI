"""LOO-PIT of the per-model noise variant (MX_MODEL_NOISE=1): the predictive draws with the
cell's own noise sd sigma_b[b] * exp(tau * u[m]). Same outputs as variant_pit.py."""
import sys
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from scipy.stats import norm
from scipy.special import logsumexp
from multiaxis_eci.analysis.fitspec import FitSpec
from multiaxis_eci.ppc import boundary_mask, loo_weights, pointwise_log_lik, posterior_predictive_mirt, _pull_flat
from multiaxis_eci.config import PIT_TIE_SEED
KEEP = ["A", "theta", "theta_pos", "alpha", "D", "phi_b", "sigma_b", "ceiling_d", "noise_model_tau", "noise_model_z"]
tr = Path(sys.argv[1]); out = Path(sys.argv[2]); S = 2000
CH = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
with xr.open_dataset(tr, group="posterior") as post:
    spec = FitSpec.from_trace(az.InferenceData(posterior=post), tr)
    keep_vars = [v for v in KEEP if v in post]
idata = spec.open_posterior(keep=keep_vars, chains=CH, path=tr, log_lik=True)
data, floor_c, n_eff = spec.load_data(idata)
bn = spec.binomial_n(data)
mu = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=S, binomial_n=bn, return_mean=True)
sig, tau, u = _pull_flat(idata.posterior, ["sigma_b", "noise_model_tau", "noise_model_z"], S)
so = sig[:, data.bench_idx] * np.exp(tau.reshape(-1, 1) * u[:, data.model_idx])
phi = 1 / (4 * so ** 2) - 1
rng = np.random.default_rng(7)
mu = np.clip(mu, 1e-15, 1 - 1e-15)
y = rng.beta(mu * phi, (1 - mu) * phi)
item = np.zeros(data.n_obs, bool)
if bn is not None:
    n = np.asarray(bn, float); item = np.isfinite(n) & (n > 0)
    ni = np.rint(n[item]).astype(np.int64); y[:, item] = rng.binomial(ni, y[:, item]) / ni
ll = pointwise_log_lik(idata, S)
keep = ~boundary_mask(data)
w, k = loo_weights(ll[:, keep])
obs = data.scores[keep][None, :]
tie = np.random.default_rng(PIT_TIE_SEED).uniform(size=w.shape)
yr = y[:, keep]
pit = np.clip((w * ((yr < obs) + tie * (yr == obs))).sum(0), 0, 1)
rows = np.where(keep)[0]
names = data.mlookup.sort_values("model_idx")["model"].to_numpy()
benches = data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
elpd_i = logsumexp(np.log(np.clip(w, 1e-300, None)) + ll[:, keep], axis=0)
uz = u.mean(0)
df = pd.DataFrame({"model": names[data.model_idx[rows]], "benchmark": benches[data.bench_idx[rows]],
                   "score": data.scores[rows], "pit": pit, "pareto_k": k, "item_in_data": item[rows],
                   "noise_u": uz[data.model_idx[rows]], "elpd_i": elpd_i})
df.to_csv(out, index=False)
def s(x):
    x = np.asarray(x); z = norm.ppf(np.clip(x, 1e-4, 1 - 1e-4))
    return (f"n={len(x):5d} var={x.var():.4f} in90={((x>.05)&(x<.95)).mean():.3f} "
            f"<.01={(x<.01).mean():.4f} >.99={(x>.99).mean():.4f} |z|<.674={(np.abs(z)<.674).mean():.3f}")
print(tr.parent.name, f"tau {tau.mean():.3f} [{np.quantile(tau,.05):.3f}, {np.quantile(tau,.95):.3f}]",
      f"elpd_loo {elpd_i.sum():.1f} k>0.7 {(k>0.7).sum()}")
print("  all  ", s(pit)); print("  item ", s(pit[item[rows]])); print("  cont ", s(pit[~item[rows]]))
