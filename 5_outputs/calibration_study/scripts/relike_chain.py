"""Copy of a single-chain K-axis trace whose stored log-likelihood is recomputed under another bound of the shared noise.

  python relike_chain.py ONE.nc OUT.nc MANY.nc --sampled 4e-2 --to 4e-4

For chain 24 of the 20261215 flagship, sampled with config.NOISE_MIN_4V = 4e-2 beside 49 chains at 4e-4: every chain
of a trace must hold the same likelihood (integrated_pit checks it). MANY gives the data and structure. The draws are not
touched. First checks that the bound of `--sampled` reproduces what ONE stores.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "2_model"), str(ROOT / "4_diagnostics")]
import integrated_loo as il  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("one"), p.add_argument("out"), p.add_argument("many")
p.add_argument("--sampled", type=float, required=True), p.add_argument("--to", type=float, required=True)
a = p.parse_args()
ctx = il.fit_context(Path(a.many))
with xr.open_dataset(a.one, group="posterior") as post:
    n, chunks = post.sizes["draw"], np.array_split(np.arange(post.sizes["draw"]), max(1, post.sizes["draw"] // 50))
    with h5py.File(a.one) as h:
        stored = h["log_likelihood/obs"][0]
    new, gap = np.empty_like(stored), 0.0
    for d in chunks:
        sub = post.isel(draw=d)
        f = il.fit_arrays(sub, [0], {**ctx, "noise_min_4v": a.sampled})
        gap = max(gap, float(np.abs(il.conditional_loglik(f) - stored[d]).max()))
        new[d] = il.conditional_loglik({**f, "min_4v": a.to})
assert gap < 1e-4, f"--sampled {a.sampled} does not reproduce the stored likelihood (gap {gap})"
diff = (new - stored).astype(float).sum(1)
print(f"{n} draws, reproduced to {gap:.1e}; change of the log-likelihood per draw: mean {diff.mean():.2f}, sd {diff.std():.2f}, "
      f"min {diff.min():.1f}, max {diff.max():.1f}")
subprocess.run(["cp", "-c", a.one, a.out], check=True)
with h5py.File(a.out, "r+") as h:
    h["log_likelihood/obs"][0] = new
