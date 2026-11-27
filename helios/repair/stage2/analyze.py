"""Stage 2, part 4: the report and the decision (rules fixed in DESIGN.md, "Stage 2", before any run).

Reads the Stage-2 selection (<data>), the compiled LOCAL samples (<out>/compiled.jsonl) and, if the
benchmark ran, <out>/bench.json. Reports, per problem, what fresh sampling and LOCAL repair solved,
writes every proof that solves a never-solved problem to <out>/solved_proofs/ for a manual look,
runs simulate_router.py on the Stage-2 problems and prints the decision:

  GO    if LOCAL solves at least one problem that none of the 256 fresh attempts solved, or the
        lower end of the 95% CI of the cost AUC reduction (LOCAL r=1, test problems, output-token
        cost) is above 0. Next: Repair as a router action on lemma targets.
  STOP  otherwise: the Stage-1 gain does not carry over to hard problems.

Usage: python helios/repair/stage2/analyze.py --data amu_work/repair_stage2/data --out amu_work/repair_stage2
"""
import argparse
import collections
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPAIR = os.path.dirname(HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()

sel = json.load(open(os.path.join(args.data, "selection.json"), encoding="utf-8"))
probs = sel["problems"]
attempts = {json.loads(l)["attempt"]: json.loads(l) for l in open(os.path.join(args.data, "pilot_attempts.jsonl"), encoding="utf-8")}
rows = [json.loads(l) for l in open(os.path.join(args.out, "compiled.jsonl"), encoding="utf-8")]
rows = [r for r in rows if r["arm"] == "local" and r["attempt"] in attempts]
bench_path = os.path.join(args.out, "bench.json")
bench = json.load(open(bench_path, encoding="utf-8")) if os.path.exists(bench_path) else None

by_p = collections.defaultdict(list)
for r in rows:
    by_p[r["problem"]].append(r)

print(f"Stage 2: LOCAL repair on {len(probs)} hard problems (at most {sel['args']['max_successes']}/256 fresh attempts "
      f"solve them), {len(sel['never_solved'])} never solved; {len(attempts)} attempts, {len(rows)} LOCAL samples compiled")
no_block = sum(r.get("not_compiled") == "no lean block" for r in rows)
sys_err = sum(bool(r.get("system_errors")) for r in rows)
print(f"samples without a Lean block: {no_block} ({no_block / max(1, len(rows)):.1%}); Lean system errors: {sys_err}")

print(f"\n{'problem':18} {'split':5} {'fresh':>7} {'repair-':>8} {'samples':>7} {'solved':>6} {'attempts':>8} {'new tok':>8}")
print(f"{'':18} {'':5} {'solved':>7} {'able':>8} {'':>7} {'':>6} {'repaired':>8} {'mean':>8}")
newly, solved_dir = [], os.path.join(args.out, "solved_proofs")
tot_ok = tot_tok = 0
for p in sorted(probs):
    v, rs = probs[p], by_p.get(p, [])
    ok = [r for r in rs if r["complete"]]
    tot_ok += len(ok)
    tot_tok += sum(r["new_tokens"] for r in rs)
    rep = len({r["attempt"] for r in ok})
    mean_tok = sum(r["new_tokens"] for r in rs) / max(1, len(rs))
    flag = "  <-- NEW" if ok and v["successes"] == 0 else ""
    print(f"{p:18} {v['split']:5} {v['successes']:>3}/256 {v['eligible']:>8} {len(rs):>7} {len(ok):>6} {rep:>8} {mean_tok:>8.0f}{flag}")
    if ok and v["successes"] == 0:
        newly.append(p)
        os.makedirs(solved_dir, exist_ok=True)
        for r in ok:
            open(os.path.join(solved_dir, f"{p}__{r['id']}.lean"), "w", encoding="utf-8").write(r.get("code") or "")

fresh_eff = sum(v["rate"] for v in probs.values()) / sum(v["fresh_mean_tokens"] for v in probs.values()) * 1e6
local_eff = tot_ok / max(1, tot_tok) * 1e6
print(f"\nsuccesses per million new tokens on these problems: FRESH {fresh_eff:.2f}, LOCAL {local_eff:.2f} "
      f"(LOCAL: {tot_ok} of {len(rows)} samples, {tot_tok / 1e6:.1f}M tokens)")
print(f"never-solved problems that LOCAL solved: {len(newly)}" + (f": {', '.join(newly)}" if newly else ""))
if newly:
    print(f"  their proofs are in {solved_dir}/ -- read them before claiming anything (e.g. no `sorry`, the original statement)")

if bench:
    print(f"\nbenchmark: an uncached prompt token costs alpha = {bench['alpha']:.4f} generated tokens of GPU time "
          f"(FLOPs would say 1); repairing right after generating (warm cache) takes {bench['warm_over_cold']:.2f}x "
          f"the time of a cold repair")
else:
    print("\nbenchmark: no bench.json (the bench job failed or did not run); prompt tokens are charged at alpha = 1")


def simulate(alpha, out):
    cmd = [sys.executable, os.path.join(REPAIR, "simulate_router.py"), "--data", args.data,
           "--compiled", os.path.join(args.out, "compiled.jsonl"), "--out", out, "--policies", "local",
           "--alpha", str(alpha), "--boot", str(args.boot), "--splits", "all", "test", "train",
           "--title", f"Stage 2: {len(probs)} hard PutnamBench problems, prefill not counted"]
    subprocess.run(cmd, check=True)
    return json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))["runs"]


print("\n--- router simulation (simulate_router.py) ---", flush=True)
alpha = bench["alpha"] if bench else 1.0
runs = simulate(alpha, os.path.join(args.out, "router_sim"))
if bench:
    print(f"\n--- the same with alpha = 1 (prompt tokens at the FLOPs of generated ones) ---", flush=True)
    runs_flops = simulate(1.0, os.path.join(args.out, "router_sim_flops"))

primary_split = "test"
prim = runs.get("output_test", {}).get("local_r1")
if prim is None or not all(math.isfinite(x) for x in prim["ci95"]):
    primary_split, prim = "all", runs["output_all"]["local_r1"]   # no fresh success on test problems: no reference area
lo = prim["ci95"][0]
print(f"\nprimary: LOCAL r=1, {primary_split} problems, output-token cost: cost AUC reduction "
      f"{prim['cost_auc_reduction_pct']:.1f}%, 95% CI [{prim['ci95'][0]:+.1f}, {prim['ci95'][1]:+.1f}]")
for mode in ("cache_prefix", "uncached"):
    m = runs.get(f"{mode}_{primary_split}", {}).get("local_r1")
    if m:
        print(f"  with {mode} prompt cost at alpha = {alpha:.3g}: {m['cost_auc_reduction_pct']:.1f}%, "
              f"95% CI [{m['ci95'][0]:+.1f}, {m['ci95'][1]:+.1f}]")

json.dump({"never_solved_now_solved": newly, "local_succ_per_Mtok": local_eff, "fresh_succ_per_Mtok": fresh_eff,
           "primary_split": primary_split, "primary": prim, "alpha": alpha, "bench": bench,
           "samples": len(rows), "no_lean_block": no_block},
          open(os.path.join(args.out, "analysis_stage2.json"), "w"), indent=1)

if newly or lo > 0:
    why = []
    if newly:
        why.append(f"LOCAL solved {len(newly)} problem(s) that 256 fresh attempts never solved")
    if lo > 0:
        why.append("the cost AUC reduction's 95% CI is above 0 on the hard problems")
    print("\nDECISION: GO: " + " and ".join(why) + ". Next: Repair as a router action on lemma targets (DESIGN.md).")
else:
    print("\nDECISION: STOP: LOCAL solved no never-solved problem and its cost AUC reduction's 95% CI reaches 0 on "
          "the hard problems; the Stage-1 gain does not carry over. Write up Stage 1 as it is.")
