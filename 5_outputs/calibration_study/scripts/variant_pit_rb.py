"""LOO-PIT of the release x benchmark variant (MX_RELBENCH=1). Two predictives per cell:
pit     : eta + tau*z[group] with the group's posterior z (in-distribution LOO, siblings seen);
pit_new : eta + a fresh N(0, tau) draw, as a release seen on none of its variants on that
          benchmark (what a held-out block of a new release gets).
Usage: variant_pit_rb.py TRACE OUT.csv"""
import sys
from pathlib import Path
import arviz as az, numpy as np, pandas as pd, xarray as xr
from scipy.stats import norm
from scipy.special import logsumexp, expit
import multiaxis_eci.ppc as ppc
from multiaxis_eci.analysis.fitspec import FitSpec
from multiaxis_eci.ppc import boundary_mask, loo_weights, pointwise_log_lik, _pull_flat
from multiaxis_eci.config import PIT_TIE_SEED
from multiaxis_eci.lineage import trace_lineage_structure
from multiaxis_eci.models.mirt import relbench_groups
KEEP = ["A", "theta", "theta_pos", "alpha", "D", "phi_b", "sigma_b", "ceiling_d", "relbench_tau", "relbench_z"]
tr = Path(sys.argv[1]); out = Path(sys.argv[2]); S = 2000
with xr.open_dataset(tr, group="posterior") as post:
    spec = FitSpec.from_trace(az.InferenceData(posterior=post), tr)
    keep_vars = [v for v in KEEP if v in post]
idata = spec.open_posterior(keep=keep_vars, chains=None, path=tr, log_lik=True)
data, floor_c, n_eff = spec.load_data(idata)
bn = spec.binomial_n(data)
lin = trace_lineage_structure(data.mlookup, tr, post=idata.posterior)
gid, n_g = relbench_groups(data, lin)
tau, z = _pull_flat(idata.posterior, ["relbench_tau", "relbench_z"], S)
tau = tau.reshape(-1)
has = gid >= 0
rng = np.random.default_rng(11)
def mean_with(add):
    orig = ppc.expit
    ppc.expit = lambda e: expit(e + add)
    try:
        return ppc.posterior_predictive_mirt(idata, data, floor_c=floor_c, n_eff=n_eff, max_draws=S,
                                             binomial_n=bn, return_mean=True)
    finally:
        ppc.expit = orig
add_post = np.where(has[None, :], tau[:, None] * z[:, np.where(has, gid, 0)], 0.0)
add_new = tau[:, None] * rng.standard_normal((len(tau), data.n_obs))
phi = _pull_flat(idata.posterior, ["phi_b"], S)[0][:, data.bench_idx]
item = np.zeros(data.n_obs, bool)
if bn is not None:
    n = np.asarray(bn, float); item = np.isfinite(n) & (n > 0)
def draw(mu):
    mu = np.clip(mu, 1e-15, 1 - 1e-15)
    y = rng.beta(mu * phi, (1 - mu) * phi)
    if item.any():
        ni = np.rint(n[item]).astype(np.int64); y[:, item] = rng.binomial(ni, y[:, item]) / ni
    return y
y_post = draw(mean_with(add_post)); y_new = draw(mean_with(add_new))
ll = pointwise_log_lik(idata, S)
keep = ~boundary_mask(data)
w, k = loo_weights(ll[:, keep])
obs = data.scores[keep][None, :]
tie = np.random.default_rng(PIT_TIE_SEED).uniform(size=w.shape)
def pit_of(y):
    yr = y[:, keep]; return np.clip((w * ((yr < obs) + tie * (yr == obs))).sum(0), 0, 1)
pit, pit_new = pit_of(y_post), pit_of(y_new)
rows = np.where(keep)[0]
names = data.mlookup.sort_values("model_idx")["model"].to_numpy()
benches = data.blookup.sort_values("benchmark_idx")["benchmark"].to_numpy()
elpd_i = logsumexp(np.log(np.clip(w, 1e-300, None)) + ll[:, keep], axis=0)
df = pd.DataFrame({"model": names[data.model_idx[rows]], "benchmark": benches[data.bench_idx[rows]],
                   "score": data.scores[rows], "pit": pit, "pit_new": pit_new, "pareto_k": k,
                   "item_in_data": item[rows], "group": gid[rows], "elpd_i": elpd_i})
df.to_csv(out, index=False)
def s(x):
    x = np.asarray(x); zz = norm.ppf(np.clip(x, 1e-4, 1 - 1e-4))
    return (f"n={len(x):5d} var={x.var():.4f} in90={((x>.05)&(x<.95)).mean():.3f} "
            f">.99={(x>.99).mean():.4f} |z|<.674={(np.abs(zz)<.674).mean():.3f} mz2={(zz**2).mean():.3f}")
print(tr.parent.name, f"tau_rb {tau.mean():.3f} [{np.quantile(tau,.05):.3f}, {np.quantile(tau,.95):.3f}]",
      f"groups {n_g} cells-in-groups {has.sum()} elpd_loo {elpd_i.sum():.1f} k>0.7 {(k>0.7).sum()}")
g = has[rows]
print("  all       ", s(pit)); print("  grouped   ", s(pit[g])); print("  singleton ", s(pit[~g]))
print("  new all   ", s(pit_new)); print("  new grouped", s(pit_new[g]))
