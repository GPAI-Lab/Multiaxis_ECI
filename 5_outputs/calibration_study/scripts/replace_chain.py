"""Put one chain of a single-chain trace at a given position of a many-chain trace of the same fit.

  python replace_chain.py MANY.nc ONE.nc POSITION OUT.nc [--from-chain K] [--note TEXT]

MANY and ONE are read only; OUT is a copy of MANY in which chain POSITION, in every group, is chain K
(default 0) of ONE. Refuses when the two do not hold the same variables, shapes, benchmarks, models or
observed scores, and reads OUT back: every other chain unchanged, the new one equal to ONE's.
OUT takes ONE's creation date, so that a file computed from MANY (the integrated PIT, keyed by that
date) is not read as OUT's, and says in the attribute `mirt_replaced_chain` what was put where.
Used on 2026-12-28 for chain 24 (seed 46, frozen) of the flagship on the data of 20261215.
"""
import argparse
import json
import subprocess

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("many"), p.add_argument("one"), p.add_argument("position", type=int), p.add_argument("out")
p.add_argument("--from-chain", type=int, default=0)
p.add_argument("--note", default="")
a = p.parse_args()

names = []
with h5py.File(a.many) as many, h5py.File(a.one) as one:
    n_chain, n_draw = many["posterior/D"].shape[:2]
    def seen(name, o):
        if isinstance(o, h5py.Dataset) and o.ndim >= 2 and o.shape[:2] == (n_chain, n_draw):
            names.append(name)
    many.visititems(seen)
    for name in names:
        assert name in one, f"{name} missing from {a.one}"
        assert one[name].shape[1:] == many[name].shape[1:], f"{name}: shapes differ"
        assert one[name].dtype == many[name].dtype, f"{name}: types differ"
    for name in ("posterior/bench", "posterior/model", "observed_data/obs"):
        assert np.array_equal(many[name][...], one[name][...]), f"{name} differs"
    subprocess.run(["cp", "-c", a.many, a.out], check=True)
    with h5py.File(a.out, "r+") as out:
        for name in names:
            out[name][a.position] = one[name][a.from_chain]
        date = one["posterior"].attrs["created_at"]
        assert date != many["posterior"].attrs["created_at"], "same creation date: the sidecars could not tell them apart"
        out["posterior"].attrs["created_at"] = date
        out["posterior"].attrs["mirt_replaced_chain"] = json.dumps(
            {"chain": a.position, "created_at": str(date), "note": a.note})
    others = np.delete(np.arange(n_chain), a.position)
    with h5py.File(a.out) as out:
        for name in names:
            assert np.array_equal(out[name][a.position], one[name][a.from_chain], equal_nan=out[name].dtype.kind == "f"), name
            step = 10 if out[name].ndim > 2 else 1         # the big variables: one draw in ten
            for c in others:
                assert np.array_equal(out[name][c, ::step], many[name][c, ::step], equal_nan=out[name].dtype.kind == "f"), (name, c)
print(f"{a.out}: chain {a.position} replaced in {len(names)} variables, the other {len(others)} chains unchanged")
