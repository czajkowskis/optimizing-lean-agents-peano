"""E0 checks (PLAN.md): prep, formats, Lean. Prints E0_OK or E0_FAILED and which check failed.
  python check_e0.py --data <dir> --elig <pilot_attempts.jsonl the stage was built from>"""
import argparse, collections, json, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--elig", required=True, help="pilot_attempts.jsonl the stage was built from"); ap.add_argument("--samples", type=int, default=2); a = ap.parse_args()
J = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
A = J(f"{a.data}/arms.jsonl"); R = J(f"{a.data}/compiled.jsonl"); E = {e["attempt"]: e for e in J(f"{a.data}/attempts.jsonl")}; OLD = {e["attempt"]: e for e in J(a.elig)}; p = json.load(open(f"{a.data}/prep.json")); bad = []
def chk(name, ok, msg): print(("ok   " if ok else "FAIL ") + name + ": " + msg); bad.extend([] if ok else [name])
K = {(x["attempt"], x["arm"]): x for x in A}
same = sum(K[t, "back"]["kept"] == [[OLD[t]["ids_file"], 0, OLD[t]["cut_back"]]] for t in E); chk("BACK = old cut", same == len(E), f"{same}/{len(E)}")
blk = sum(K[t, "block"]["kept"] == [[E[t]["ids_file"], 0, E[t]["loc"]["proof_start"]]] for t in E); chk("BLOCK differs only in the cut", blk == len(E), f"{blk}/{len(E)}")
chk("located (fence on a token boundary and cuts reproduced)", p["located"] >= .99 * p["eligible"], f"{p['located']}/{p['eligible']} {p['why']}")
chk("complete", len(R) == a.samples * len(A) == len({r['id'] for r in R}), f"{len(R)} compiled of {a.samples * len(A)}")
by = collections.defaultdict(list)
for r in R: by[r["arm"]].append(r)
for arm, v in sorted(by.items()):
    c = np.mean([r["not_compiled"] is None for r in v]); cap = np.mean([r["finish_reason"] == "length" for r in v])
    print(f"     {arm:13} n {len(v):5}  closes a block and keeps the statement {c:.3f}  hits the cap {cap:.3f}  mean new tokens {np.mean([r['new_tokens'] for r in v]):.0f}  mean prompt {np.mean([r['prompt_len'] for r in v]):.0f}  success {np.mean([r['complete'] for r in v]):.3f} (bug finding only)")
for arm in ("none", "prefix"): chk(f"{arm} format", np.mean([r["not_compiled"] is None for r in by[arm]]) >= .9, f"{np.mean([r['not_compiled'] is None for r in by[arm]]):.3f} (need 0.90)")
se = np.mean([bool(r.get("system_errors")) for r in R]); chk("Lean system errors", se <= .05, f"{se:.3f} (at most 0.05)")
print("E0_OK" if not bad else "E0_FAILED: " + ", ".join(bad)); sys.exit(0 if not bad else 3)
