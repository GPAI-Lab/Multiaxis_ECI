"""Post-hoc predictive variants on a fitted trace (best mode), LOO-weighted, no refit:
  base   : the model's own predictive (Beta-binomial on item rows)
  trunc  : the same, truncated at each draw's ceiling d (P(y < obs | y <= d))
  nobinom: item rows drawn from Beta(mu, phi) alone (the binomial item noise removed)
  both   : nobinom + trunc
Writes a per-cell csv with the four PITs."""
import sys
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from multiaxis_eci.analysis.fitspec import FitSpec, best_mode_chains
from multiaxis_eci.ppc import (boundary_mask, loo_weights, pointwise_log_lik,
                               posterior_predictive_mirt, _pull_flat)
from multiaxis_eci.config import PIT_TIE_SEED
KEEP = ["A", "theta", "theta_pos", "alpha", "D", "phi_b", "ceiling_d", "comp_offset", "comp_beta"]
tr = Path(sys.argv[1]); out = Path(sys.argv[2]); S = 2000
with xr.open_dataset(tr, group="posterior") as post:
    spec = FitSpec.from_trace(az.InferenceData(posterior=post), tr)
idata = spec.open_posterior(keep=KEEP, chains=best_mode_chains(tr), path=tr, log_lik=True)
data, floor_c, n_eff = spec.load_data(idata)
bn = spec.binomial_n(data)
y = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=S, binomial_n=bn)
mu = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=S,
                               binomial_n=bn, return_mean=True)
phi, d = _pull_flat(idata.posterior, ["phi_b", "ceiling_d"], S)
ll = pointwise_log_lik(idata, S)
keep = ~boundary_mask(data)
rng = np.random.default_rng(7)
ph = phi[:, data.bench_idx]
p = rng.beta(np.clip(mu * ph, 1e-9, None), np.clip((1 - mu) * ph, 1e-9, None))
item = np.isfinite(np.asarray(bn, float)) if bn is not None else np.zeros(data.n_obs, bool)
y_nb = np.where(item[None, :], p, y)
dd = d[:, data.bench_idx]
w, k = loo_weights(ll[:, keep])
obs = data.scores[keep][None, :]
tie = np.random.default_rng(PIT_TIE_SEED).uniform(size=w.shape)
def pit(yr, trunc):
    yr = yr[:, keep]
    below = (yr < obs) + tie * (yr == obs)
    if not trunc:
        return np.clip((w * below).sum(0), 0, 1)
    ok = yr <= dd[:, keep] + 1e-12
    den = (w * ok).sum(0)
    return np.clip((w * below * ok).sum(0) / np.where(den > 0, den, np.nan), 0, 1)
rows = np.where(keep)[0]
names = data.mlookup.sort_values("model_idx")["model"].to_numpy()
benches = data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
df = pd.DataFrame({"model": names[data.model_idx[rows]], "benchmark": benches[data.bench_idx[rows]],
                   "item": item[rows], "pareto_k": k,
                   "mass_above_d": (w * (y[:, keep] > dd[:, keep])).sum(0),
                   "pit_base": pit(y, False), "pit_trunc": pit(y, True),
                   "pit_nobinom": pit(y_nb, False), "pit_both": pit(y_nb, True)})
df.to_csv(out, index=False)
def s(x):
    x = x.dropna()
    return f"n={len(x)} var={x.var():.4f} <.05={(x<.05).mean():.3f} >.95={(x>.95).mean():.3f} in90={((x>.05)&(x<.95)).mean():.3f}"
for c in ["pit_base", "pit_trunc", "pit_nobinom", "pit_both"]:
    print(f"{c:12s} all: {s(df[c])}\n{'':12s} item: {s(df.loc[df.item, c])}\n{'':12s} cont: {s(df.loc[~df.item, c])}")
print("cells with >5% predictive mass above d:", int((df.mass_above_d > .05).sum()))
