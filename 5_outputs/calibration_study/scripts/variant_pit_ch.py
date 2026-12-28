"""LOO-PIT of a K=1 (or any) calib-noise variant on every non-boundary score, mixture-aware:
when the trace has `outlier_eps`, a share eps of each draw's predictive is uniform (on k/N for
item rows). Prints the summaries (all / item / continuous / binomial-dominated item rows) and the
LOO elpd, writes a per-cell csv. Run with PYTHONPATH on Multiaxis_ECI-calib/2_model."""
import sys
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from scipy.stats import norm
from multiaxis_eci.analysis.fitspec import FitSpec
from multiaxis_eci.ppc import (boundary_mask, loo_weights, pointwise_log_lik,
                               posterior_predictive_mirt, _pull_flat)
from multiaxis_eci.config import PIT_TIE_SEED
KEEP = ["A", "theta", "theta_pos", "alpha", "D", "phi_b", "ceiling_d", "comp_offset",
        "comp_beta", "outlier_eps"]
tr = Path(sys.argv[1]); out = Path(sys.argv[2]); S = 2000
CH = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
with xr.open_dataset(tr, group="posterior") as post:
    spec = FitSpec.from_trace(az.InferenceData(posterior=post), tr)
    keep_vars = [v for v in KEEP if v in post]
idata = spec.open_posterior(keep=keep_vars, chains=CH, path=tr, log_lik=True)
data, floor_c, n_eff = spec.load_data(idata)
bn = spec.binomial_n(data)
y = posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=S, binomial_n=bn)
item = np.isfinite(np.asarray(bn, float)) if bn is not None else np.zeros(data.n_obs, bool)
eps_mean = None
if "outlier_eps" in idata.posterior:
    eps = _pull_flat(idata.posterior, ["outlier_eps"], S)[0].reshape(-1, 1)
    eps_mean = float(eps.mean())
    rng = np.random.default_rng(11)
    u = rng.uniform(size=y.shape)
    nn = np.where(item, np.asarray(bn, float), 0.0)
    unif = np.where(item[None, :], np.floor(u * (nn + 1)) / np.where(item, nn, 1.0), u)
    y = np.where(rng.uniform(size=y.shape) < eps, unif, y)
ll = pointwise_log_lik(idata, S)
keep = ~boundary_mask(data)
w, k = loo_weights(ll[:, keep])
obs = data.scores[keep][None, :]
tie = np.random.default_rng(PIT_TIE_SEED).uniform(size=w.shape)
yr = y[:, keep]
pit = np.clip((w * ((yr < obs) + tie * (yr == obs))).sum(0), 0, 1)
phi = _pull_flat(idata.posterior, ["phi_b"], S)[0].mean(0)[data.bench_idx[keep]]
nk = np.asarray(bn, float)[keep] if bn is not None else np.full(keep.sum(), np.nan)
binom_share = np.where(np.isfinite(nk), 1 / (1 + (nk - 1) / (phi + 1)), np.nan)
rows = np.where(keep)[0]
names = data.mlookup.sort_values("model_idx")["model"].to_numpy()
benches = data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
df = pd.DataFrame({"model": names[data.model_idx[rows]], "benchmark": benches[data.bench_idx[rows]],
                   "score": data.scores[rows], "pit": pit, "pareto_k": k,
                   "item_in_data": np.isfinite(np.asarray(load_n := __import__(
                       "multiaxis_eci.data", fromlist=["load_binomial_n"]).load_binomial_n(data), float))[rows],
                   "phi_b": phi, "binom_share": binom_share})
df.to_csv(out, index=False)
from scipy.special import logsumexp
elpd_i = logsumexp(np.log(np.clip(w, 1e-300, None)) + ll[:, keep], axis=0)
class _L: pass
loo = _L(); loo.elpd_loo = float(elpd_i.sum()); loo.se = float(np.sqrt(len(elpd_i) * elpd_i.var()))
loo.p_loo = float("nan")
df["elpd_i"] = elpd_i; df.to_csv(out, index=False)
def s(x):
    x = np.asarray(x); z = norm.ppf(np.clip(x, 1e-4, 1 - 1e-4))
    return (f"n={len(x):5d} var={x.var():.4f} in90={((x>.05)&(x<.95)).mean():.3f} "
            f"<.01={(x<.01).mean():.4f} >.99={(x>.99).mean():.4f} |z|<.674={(np.abs(z)<.674).mean():.3f}")
print(tr.parent.name, "eps", eps_mean, f"elpd_loo {loo.elpd_loo:.1f} (se {loo.se:.1f}) p_loo {loo.p_loo:.1f}",
      f"k>0.7 {(k>0.7).sum()}")
it = df.item_in_data.to_numpy()
print("  all  ", s(pit)); print("  item ", s(pit[it])); print("  cont ", s(pit[~it]))
bs = df.binom_share
if bs.notna().any():
    print("  item, binomial share > 0.85 ", s(pit[bs > .85]))
    print("  item, binomial share < 0.5  ", s(pit[bs < .5]))
