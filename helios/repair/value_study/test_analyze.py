"""Synthetic tests of analyze.py's decision: how often each reading comes out when the truth is known. No GPU.
  uv run --no-project --with numpy python helios/repair/value_study/test_analyze.py"""
import collections, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from analyze import *
from power_contrast import m, rho
def world(rng, p1, p2, nprob=50, natt=27, ns=4):
    """true per-token ratios PREFIX/NONE = p1, BACK/PREFIX = p2 (equal lengths, so per sample too)."""
    rows, prob = [], {}; c = (1 - rho) / rho
    for i in range(nprob):
        mu = min(rng.choice(m), .3)
        for j in range(natt):
            at = f"p{i}a{j}"; prob[at] = f"p{i}"
            for arm, r in (("prefix", 1.), ("none", p1), ("back", 1 / p2), ("block", 1.)):
                q = min(mu / r, .95); p = rng.beta(q * c, (1 - q) * c) if q > 0 else 0.
                for s in range(ns): rows.append(dict(arm=arm, attempt=at, complete=bool(rng.random() < p), new_tokens=float(1424 * rng.lognormal(-.405, .9)), prompt_len=5000))
    return rows, prob
if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for nm, p1, p2 in (("null", 1, 1), ("keep lines, drop thinking", 1.8, .55), ("both help", 1.8, 1.8), ("no-thinking wins", .55, 1), ("lines only", 1.8, 1), ("reasoning only", 1, 1.8)):
        out = collections.Counter(); rng = np.random.default_rng(3)
        for _ in range(n): rows, prob = world(rng, p1, p2); out[primary(Data(rows, prob, 1000))[3].split(" (")[0]] += 1
        print(f"{nm:26} P1 {p1} P2 {p2}: " + "; ".join(f"{k} {v / n:.2f}" for k, v in out.most_common(4)), flush=True)
    r = holm({"a": .01, "b": .04, "c": .03, "d": .005}); assert np.allclose([r[k] for k in "abcd"], [.03, .06, .06, .02]), r
    print("holm ok")
