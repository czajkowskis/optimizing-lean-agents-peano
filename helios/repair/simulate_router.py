"""Offline cost-quality simulation of a Fresh / Repair / Terminate router from the repair pilot.

The question: if the paper's whole-proof prover could also *repair* a failed attempt (resample
from a cut point in it), would the cost-quality curve move, and by how much? It is scored with
the paper's own metric (proof_simulation/evaluation.py: cost AUC reduction over the fixed-k
baseline, k = 1..64, with fixed-1 and fixed-64 as anchors).

Model of one problem (the paper's i.i.d. assumption, one target per problem):
  * a FRESH attempt succeeds with the problem's baseline rate (256 Helios attempts) and costs the
    problem's mean output tokens;
  * a failed attempt is repairable with probability eligible / failed (Lean gives a positioned
    error inside the model's block, at least 3 proof lines in, and no token-limit hit: the
    pilot's own eligibility rule);
  * a repairable failure is one of the pilot's attempts of that problem, drawn with the
    eligible pool's high/low gate proportions, and its real compiled repair samples are used,
    in random order, stopping at the first success.
A policy is "FRESH, then up to r repairs of it with arm X, then FRESH again", at most k fresh
attempts, Terminate after k. Each step is i.i.d., so the expectations are exact:
  q = P(step solves) = rho + (1 - rho) e S_r,   c = E[step cost] = T + (1 - rho) e C_r,
  P(solved within k) = 1 - (1 - q)^k,           E[cost] = c (1 - (1 - q)^k) / q.

Cost is output tokens (the paper's SFLOPs up to the constant 8B parameters). --cost picks how
prompt (prefill) tokens are charged, at the same compute per token as generation:
  output        the paper's rule: prompt tokens are free;
  cache_prefix  every prompt token is charged except the LOCAL/BACK prefix, which is the attempt
                that was just generated and so a prefix-cache hit; FEEDBACK's prompt is new text
                (failed proof + Lean error) and is charged in full;
  uncached      every prompt token is charged, the pessimistic bound.
A charged prompt token costs --alpha generated tokens (default 1: equal FLOPs).

Uncertainty: a two-level bootstrap, resampling problems and, within each, its pilot attempts.

Families:
  fixed           FRESH only (the paper's fixed-step baseline)
  local|back|feedback  r = 1..4 repairs with that arm
  entropy_gate    LOCAL if the error line is high-entropy, else BACK (the pilot's C-back): the
                  negative control, since the pilot found no interaction
  back_kindgate   BACK, but no repair for error kinds where BACK's successes per M tokens on the
                  TRAIN problems are below FRESH's; evaluated on the test problems

Options for Stage 2 (stage2/analyze.py runs it this way): --data <Stage-2 data folder>,
--policies local, --alpha <measured by stage2/bench.py>, --splits all test train.

Usage:
  uv run --no-project --with numpy --with matplotlib python helios/repair/simulate_router.py \
      --compiled repair/compiled.jsonl --out repair/router_sim
"""
import argparse
import collections
import importlib.util
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
# load the paper's metric by path: the proof_simulation package __init__ pulls in pandas, tqdm, ...
_spec = importlib.util.spec_from_file_location("evaluation", os.path.join(ROOT, "proof_simulation", "evaluation.py"))
_ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ev)
routing_metrics = _ev.routing_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=os.path.join(HERE, "data"))
ap.add_argument("--compiled", default=os.path.join(ROOT, "repair", "compiled.jsonl"))
ap.add_argument("--out", default=os.path.join(ROOT, "repair", "router_sim"))
ap.add_argument("--cost", nargs="+", default=["output", "cache_prefix", "uncached"],
                choices=["output", "cache_prefix", "uncached"])
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--kmax", type=int, default=64)
ap.add_argument("--policies", nargs="+", default=["local", "back", "feedback", "entropy_gate", "back_kindgate"],
                choices=["local", "back", "feedback", "entropy_gate", "back_kindgate"])
ap.add_argument("--alpha", type=float, default=1.0,
                help="cost of one charged prompt token in generated-token units (1 = equal FLOPs; "
                     "stage2/bench.py measures it in GPU time)")
ap.add_argument("--splits", nargs="+", default=["all", "test"], choices=["all", "train", "test"])
ap.add_argument("--title", default=None, help="plot title")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

sel = json.load(open(os.path.join(args.data, "selection.json"), encoding="utf-8"))
PROBS = sel["problems"]
attempts = {}
for l in open(os.path.join(args.data, "pilot_attempts.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    attempts[r["attempt"]] = {k: r[k] for k in ("problem", "split", "stratum", "kind", "prompt_len")}
samples = collections.defaultdict(lambda: collections.defaultdict(dict))   # attempt -> arm -> sample -> (ok, new, prompt)
for l in open(args.compiled, encoding="utf-8"):
    r = json.loads(l)
    samples[r["attempt"]][r["arm"]][r["sample"]] = (bool(r["complete"]), r["new_tokens"], r["prompt_len"])
ARMS = ["local", "back", "feedback"]
N_SAMP = 4
R_MAX = N_SAMP
PERMS = np.array(list(itertools.permutations(range(N_SAMP))))   # 24 orders, enumerated exactly


def prompt_weight(mode, arm):
    if mode == "output":
        return 0.0
    if mode == "cache_prefix" and arm in ("local", "back"):
        return 0.0
    return args.alpha


def repair_stats(a, arm, mode):
    """For r = 1..4: P(some of the first r samples succeeds) and E[cost of the samples used],
    averaged over every order of the 4 samples. (0, 0) if the arm has no full set of samples."""
    s = samples[a].get(arm, {})
    if len(s) != N_SAMP:
        return np.zeros(R_MAX), np.zeros(R_MAX)
    ok = np.array([s[i][0] for i in range(N_SAMP)], dtype=float)[PERMS]               # (24, 4)
    w = prompt_weight(mode, arm)
    cost = np.array([s[i][1] + w * s[i][2] for i in range(N_SAMP)], dtype=float)[PERMS]
    alive = np.cumprod(np.concatenate([np.ones((len(PERMS), 1)), 1 - ok[:, :-1]], axis=1), axis=1)  # no success before j
    S = 1 - np.cumprod(1 - ok, axis=1)                    # success within first r
    C = np.cumsum(alive * cost, axis=1)                    # sample j is paid for only if reached
    return S.mean(0), C.mean(0)


# --- error-kind gate, fixed on the TRAIN problems before looking at test ------------------------
def kind_gate():
    tr = [a for a, v in attempts.items() if v["split"] == "train" and len(samples[a].get("back", {})) == N_SAMP]
    fresh_eff = np.mean([PROBS[attempts[a]["problem"]]["rate"] for a in tr]) / \
        np.mean([PROBS[attempts[a]["problem"]]["fresh_mean_tokens"] for a in tr]) * 1e6
    by = collections.defaultdict(list)
    for a in tr:
        by[attempts[a]["kind"]] += list(samples[a]["back"].values())
    rows, excluded = {}, set()
    for k, v in sorted(by.items()):
        v = np.array(v, dtype=float)
        eff = v[:, 0].mean() / v[:, 1].mean() * 1e6
        rows[k] = {"n_samples": len(v), "back_success": v[:, 0].mean(), "back_succ_per_Mtok": eff}
        if eff < fresh_eff:
            excluded.add(k)
    return fresh_eff, rows, excluded


FRESH_EFF_TRAIN, KIND_ROWS, KIND_EXCLUDED = kind_gate() if "back_kindgate" in args.policies else (None, {}, set())

# policy -> function(attempt) -> arm or None (no repair)
RULES = {
    "local": lambda a: "local",
    "back": lambda a: "back",
    "feedback": lambda a: "feedback",
    "entropy_gate": lambda a: "local" if attempts[a]["stratum"] == "high" else "back",
    "back_kindgate": lambda a: None if attempts[a]["kind"] in KIND_EXCLUDED else "back",
}
RULES = {k: v for k, v in RULES.items() if k in args.policies}


def build_tables(mode):
    """Per problem: rho, fresh cost, e, and per policy the per-attempt (S_r, C_r) arrays and strata."""
    tab = {}
    by_prob = collections.defaultdict(list)
    for a, v in attempts.items():
        by_prob[v["problem"]].append(a)
    for p, ids in by_prob.items():
        P = PROBS[p]
        fresh_prompt = P.get("fresh_mean_prompt", np.mean([attempts[a]["prompt_len"] for a in ids]))
        failed = P["attempts"] - P["successes"]
        t = {"rho": P["rate"], "T": P["fresh_mean_tokens"] + prompt_weight(mode, "fresh") * fresh_prompt,
             "e": P["eligible"] / failed, "w_high": P["high"] / P["eligible"], "split": P["split"],
             "high": np.array([attempts[a]["stratum"] == "high" for a in ids]), "pol": {}}
        for name, rule in RULES.items():
            S, C = np.zeros((len(ids), R_MAX)), np.zeros((len(ids), R_MAX))
            for i, a in enumerate(ids):
                arm = rule(a)
                if arm:
                    S[i], C[i] = repair_stats(a, arm, mode)
            t["pol"][name] = (S, C)
        tab[p] = t
    return tab


def problem_curve(t, pol, r, idx=None, kmax=64):
    """Expected (cost, solved) for k = 1..kmax for one problem. idx resamples its pilot attempts."""
    rho, T, e = t["rho"], t["T"], t["e"]
    if pol == "fixed" or r == 0:
        Sr = Cr = 0.0
    else:
        S, C = t["pol"][pol]
        high = t["high"]
        if idx is not None:
            S, C, high = S[idx], C[idx], high[idx]
        # weight the strata as in the eligible pool; a stratum without pilot attempts gets none
        parts = [(m, w) for m, w in ((high, t["w_high"]), (~high, 1 - t["w_high"])) if m.any() and w > 0]
        wsum = sum(w for _, w in parts)
        Sr = sum(w / wsum * S[m, r - 1].mean() for m, w in parts)
        Cr = sum(w / wsum * C[m, r - 1].mean() for m, w in parts)
    q = rho + (1 - rho) * e * Sr
    c = T + (1 - rho) * e * Cr
    k = np.arange(1, kmax + 1)
    solved = 1 - (1 - q) ** k
    cost = c * solved / q if q > 0 else c * k
    return cost, solved


def family_curve(tab, probs, pol, r, idxs=None):
    cs, ss = [], []
    for j, p in enumerate(probs):
        c, s = problem_curve(tab[p], pol, r, None if idxs is None else idxs[j], args.kmax)
        cs.append(c); ss.append(s)
    return np.mean(cs, 0) / 1e6, np.mean(ss, 0)   # M tokens per problem, solve rate


def metrics(fixed, fam):
    try:
        m = routing_metrics(list(zip(*fixed)), list(zip(*fam)))
    except ValueError:   # e.g. a bootstrap draw where fresh sampling solves nothing: no reference area
        return float("nan"), float("nan")
    return m["cost_auc_reduction_pct"], m["solve_auc_gain_pct"]


def cost_at_rate(curve, rate):
    c, s = curve
    if rate > s.max():
        return float("nan")
    return float(np.interp(rate, s, c))


FAMILIES = [("fixed", 0)] + [(pol, r) for pol in RULES for r in range(1, R_MAX + 1)]
rng = np.random.default_rng(args.seed)
results = {"kind_gate": {"fresh_succ_per_Mtok_train": FRESH_EFF_TRAIN, "kinds_train": KIND_ROWS,
                         "excluded": sorted(KIND_EXCLUDED)}, "alpha": args.alpha, "runs": {}}
PAIRS = [(a, b) for a, b in (("entropy_gate", "back"), ("back_kindgate", "back"), ("back", "feedback"))
         if a in RULES and b in RULES]
lines = []
P = lines.append

P("Fresh / Repair / Terminate router, simulated from the repair pilot (paper's AUC rule, k = 1..64)")
P(f"policies: {', '.join(RULES)}; charged prompt tokens cost alpha = {args.alpha:g} generated tokens")
if "back_kindgate" in RULES:
    P(f"error-kind gate fixed on train problems: FRESH {FRESH_EFF_TRAIN:.1f} succ/Mtok; "
      f"no BACK repair for: {', '.join(sorted(KIND_EXCLUDED)) or 'none'}")
for k, v in KIND_ROWS.items():
    P(f"    {k:20} n={v['n_samples']:4}  BACK success {v['back_success']:.3f}  {v['back_succ_per_Mtok']:6.1f} succ/Mtok")

curves_for_plot = {}
for mode in args.cost:
    tab = build_tables(mode)
    for split in args.splits:
        probs = sorted(p for p in tab if split == "all" or tab[p]["split"] == split)
        if len(probs) < 2:
            continue
        fixed = family_curve(tab, probs, "fixed", 0)
        point = {}
        for pol, r in FAMILIES:
            cur = family_curve(tab, probs, pol, r)
            point[(pol, r)] = cur
        if mode == args.cost[0] and split == args.splits[0]:
            curves_for_plot = point
        # bootstrap: problems, then attempts within problem (within stratum)
        boot = collections.defaultdict(list)
        for _ in range(args.boot):
            bp = rng.choice(len(probs), len(probs))
            bprobs = [probs[i] for i in bp]
            idxs = []
            for p in bprobs:
                h = tab[p]["high"]
                ii = np.concatenate([rng.choice(np.flatnonzero(m), m.sum()) for m in (h, ~h) if m.any()])
                idxs.append(ii)
            bfixed = family_curve(tab, bprobs, "fixed", 0)
            vals = {}
            for pol, r in FAMILIES[1:]:
                vals[(pol, r)] = metrics(bfixed, family_curve(tab, bprobs, pol, r, idxs))[0]
                boot[(pol, r)].append(vals[(pol, r)])
            for a, b in PAIRS:
                for r in range(1, R_MAX + 1):
                    boot[(f"{a}-{b}", r)].append(vals[(a, r)] - vals[(b, r)])
        ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))

        P("")
        P(f"=== cost {mode}, {split} problems (n={len(probs)}) ===")
        P(f"fixed-k: k=1 {fixed[0][0]*1e3:.1f}k tok solve {fixed[1][0]:.3f}; k=16 {fixed[0][15]*1e3:.0f}k solve "
          f"{fixed[1][15]:.3f}; k=64 {fixed[0][-1]*1e3:.0f}k solve {fixed[1][-1]:.3f}")
        P(f"{'policy':16} {'r':>2} {'cost AUC red. %':>16} {'95% CI':>18} {'solve AUC gain %':>17} "
          f"{'solve@64':>9} {'cost→fixed64 rate':>18}")
        run = {"n_problems": len(probs), "fixed_solve_at_k64": float(fixed[1][-1]),
               "boot_nan": int(sum(np.isnan(v).sum() for v in boot.values()))}
        target = fixed[1][-1]
        for pol, r in FAMILIES[1:]:
            cur = point[(pol, r)]
            red, gain = metrics(fixed, cur)
            lo, hi = ci(boot[(pol, r)])
            c64 = cost_at_rate(cur, target)
            P(f"{pol:16} {r:>2} {red:16.1f} {f'[{lo:+.1f}, {hi:+.1f}]':>18} {gain:17.1f} {cur[1][-1]:9.3f} "
              f"{(c64 / fixed[0][-1] if c64 == c64 else float('nan')):17.2f}x")
            run[f"{pol}_r{r}"] = {"cost_auc_reduction_pct": red, "ci95": [lo, hi], "solve_auc_gain_pct": gain,
                                  "solve_at_k64": float(cur[1][-1]), "cost_to_fixed64_rate_ratio": c64 / fixed[0][-1]}
        if PAIRS:
            P("paired differences in cost AUC reduction (percentage points) [95% CI]:")
        for name in (f"{a}-{b}" for a, b in PAIRS):
            P("  " + name + ": " + "; ".join(
                f"r={r} {np.nanmean(boot[(name, r)]):+.1f} [{ci(boot[(name, r)])[0]:+.1f}, {ci(boot[(name, r)])[1]:+.1f}]"
                for r in range(1, R_MAX + 1)))
            for r in range(1, R_MAX + 1):
                run[f"{name}_r{r}"] = {"mean": float(np.nanmean(boot[(name, r)])), "ci95": ci(boot[(name, r)])}
        results["runs"][f"{mode}_{split}"] = run

text = "\n".join(lines) + "\n"
open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8").write(text)
json.dump(results, open(os.path.join(args.out, "results.json"), "w"), indent=1)
print(text, end="")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    show = [(("fixed", 0), "fixed-k FRESH (paper baseline)", "#555555", "-"),
            (("back", 1), "FRESH + 1 BACK repair", "#1f6fb2", "-"),
            (("back", 2), "FRESH + 2 BACK repairs", "#1f6fb2", "--"),
            (("local", 1), "FRESH + 1 LOCAL repair", "#2a9d8f", "-"),
            (("feedback", 1), "FRESH + 1 FEEDBACK repair", "#c4572a", "-")]
    for key, label, col, ls in show:
        if key not in curves_for_plot:
            continue
        c, s = curves_for_plot[key]
        ax.plot(c, s, ls, color=col, label=label, lw=1.8)
    ax.set_xscale("log")
    ax.set_xlabel("expected output tokens per problem (M)")
    ax.set_ylabel("expected solve rate")
    ax.set_title(args.title or f"{len(PROBS)} PutnamBench problems, Goedel-Prover-V2-8B, prefill not counted")
    ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "curves.png"), dpi=150)
except ImportError:
    pass
