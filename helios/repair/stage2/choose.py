"""Stage 2, part 2: check the recompiled originals against Stage 1, then choose the attempts to repair.

Reads <work>/originals_*.jsonl (originals.py). First the checks; any failure exits with code 3 and
the chain of Slurm jobs stops:
  * all 65 problems x 256 attempts are there;
  * every Stage-1 pilot attempt of these problems (632) is rebuilt to the same problem, statement
    and code, is still a failure, and gets the same LOCAL cut point as in Stage 1;
  * per problem, the number of solved attempts matches Helios (Stage-1 selection.json) to within
    --max-success-diff on every Stage-1 problem, and the compile-check originals keep their verdict.

Then the selection (DESIGN.md, "Stage 2"): problems that at most --max-successes of the 256
attempts solve (including the never-solved ones), and on each up to --per-problem failed attempts
that LOCAL can repair, chosen with a fixed seed. LOCAL-repairable means the eligibility rule of
Stage 1 without the BACK-only part: no token-limit hit, a Lean block, a positioned error inside the
model's block after the statement, and the error line starting on a token boundary. The cut is the
same as in Stage 1 (helios/repair/choose.py): the error line of the model's last ```lean4 block.

Writes <work>/data/pilot_attempts.jsonl and selection.json in the Stage-1 format, so generate.py,
compile.py and simulate_router.py run on it unchanged. ids_file points into amu_data/.

Usage: python helios/repair/stage2/choose.py --work amu_work/repair_stage2
"""
import argparse
import collections
import difflib
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPAIR = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(REPAIR, "..", ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--stage1", default=os.path.join(REPAIR, "data"))
ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B", help="for the tokenizer")
ap.add_argument("--max-successes", type=int, default=5, help="problems solved by at most this many of 256 (2%%)")
ap.add_argument("--per-problem", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-success-diff", type=int, default=2, help="largest allowed per-problem difference from Helios")
ap.add_argument("--skip-checks", action="store_true", help="offline testing only")
args = ap.parse_args()

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.model)
PIECES = np.array([tok.decode([i]) for i in range(len(tok))], dtype=object)   # token id -> its own text
asc = lambda s: re.sub(r"[^\x21-\x7e]", "", s)    # visible ASCII only (as in Stage 1)

stmt_lines, lean4_code = {}, {}
for l in open(os.path.join(REPO, "dataset", "putnam_rewrite_solved.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    stmt_lines[r["problem_id"]] = r["formal_statement"].rstrip("\n").count("\n") + 1
    lean4_code[r["problem_id"]] = r["lean4_code"].split(":= by")[0] + ":= by sorry"


def kind(msg):   # the same error kinds as Stage 1
    m = msg.split("\n")[0]
    for k, p in [("unknown identifier", r"unknown (identifier|constant)"), ("unsolved goals", r"unsolved goals"),
                 ("linarith failed", r"linarith failed"), ("type mismatch", r"type mismatch"),
                 ("rewrite failed", r"rewrite' failed|motive is not type correct"), ("omega failed", r"omega"),
                 ("simp failed", r"simp made no progress|simp failed")]:
        if re.search(p, m):
            return k
    return "other"


def local_cut(rec):
    """(cut, reason): token index in output_ids where the first error's line starts, as in Stage 1."""
    if rec["complete"]:
        return None, "solved"
    if rec["hit_limit"]:
        return None, "hit the token limit"
    if rec.get("not_compiled"):
        return None, "no lean block / bad statement"
    if rec.get("system_errors"):
        return None, "Lean system error"
    e = rec.get("first_error")
    if not e:
        return None, "failed, no positioned error"
    output_ids = np.load(os.path.join(REPO, rec["ids_file"]))["output_ids"]
    pieces = PIECES[np.asarray(output_ids)].tolist()
    text = "".join(pieces)
    blocks = list(re.finditer(r"```lean4?\n(.*?)```", text, re.S))
    if not blocks:
        return None, "no lean block in the token text"
    b0, b1 = blocks[-1].start(1), blocks[-1].end(1)
    block_lines = blocks[-1].group(1).split("\n")
    starts = np.cumsum([0] + [len(x) + 1 for x in block_lines])[:-1] + b0
    lens = np.array([len(p) for p in pieces])
    tok_ends = np.cumsum(lens) - 1
    tok_starts = tok_ends - lens + 1
    tok_line = np.searchsorted(starts, tok_ends, side="right") - 1
    in_block = (tok_ends >= b0) & (tok_ends < b1)
    code_lines = rec["code"].split("\n")
    sm = difflib.SequenceMatcher(None, [asc(x) for x in code_lines], [asc(x) for x in block_lines], autojunk=False)
    code2block = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            code2block.update({i1 + t: j1 + t for t in range(i2 - i1)})
    ci = e["line"] - 1
    if ci < stmt_lines[rec["problem"]]:
        return None, "error in statement lines"
    if ci not in code2block or not asc(code_lines[ci]):
        return None, "error line not in model block"
    j = code2block[ci]
    if not (in_block & (tok_line == j)).any():
        return None, "error line has no tokens"
    hit = np.flatnonzero(tok_starts == starts[j])
    if not len(hit):
        return None, "cut not on a token boundary"
    return int(hit[0]), None


# --- load ---------------------------------------------------------------------------------------
orig = {}
for f in sorted(glob.glob(os.path.join(args.work, "originals_*.jsonl"))):
    for l in open(f, encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        orig[r["attempt"]] = r
by_p = collections.defaultdict(list)
for r in orig.values():
    by_p[r["problem"]].append(r)
print(f"{len(orig)} original attempts on {len(by_p)} problems")

# --- checks ---------------------------------------------------------------------------------------
fails = []
sizes = collections.Counter(len(v) for v in by_p.values())
if len(orig) != 16640 or len(by_p) != 65 or set(sizes) != {256}:
    fails.append(f"expected 65 problems x 256 attempts, got {len(by_p)} problems, sizes {dict(sizes)}")
sys_err = sum(bool(r.get("system_errors")) for r in orig.values())
print(f"Lean system errors: {sys_err}")
if sys_err > len(orig) / 100:
    fails.append(f"{sys_err} Lean system errors (over 1%)")

s1 = json.load(open(os.path.join(args.stage1, "selection.json"), encoding="utf-8"))["problems"]
diffs = {p: sum(r["complete"] for r in by_p[p]) - v["successes"] for p, v in s1.items() if p in by_p}
print(f"solved attempts vs Helios on the {len(diffs)} Stage-1 problems in this set: "
      + ", ".join(f"{p} {d:+d}" for p, d in diffs.items() if d) if any(diffs.values()) else
      f"solved attempts match Helios exactly on the {len(diffs)} Stage-1 problems in this set")
big = {p: d for p, d in diffs.items() if abs(d) > args.max_success_diff}
if big:
    fails.append(f"solved counts differ from Helios by more than {args.max_success_diff}: {big}")

pilot = [json.loads(l) for l in open(os.path.join(args.stage1, "pilot_attempts.jsonl"), encoding="utf-8")]
pilot = [a for a in pilot if a["attempt"] in orig]
mism = collections.Counter()
for a in pilot:
    r = orig[a["attempt"]]
    mism["problem"] += r["problem"] != a["problem"]
    mism["statement"] += lean4_code.get(r["problem"]) != a["lean4_code"]
    mism["code"] += r.get("code") != a["orig_code"]
    mism["now solved"] += bool(r["complete"])
    cut, why = local_cut(r)
    mism["LOCAL cut"] += cut != a["cut_local"]
print(f"{len(pilot)} Stage-1 pilot attempts rebuilt; mismatches: {dict(mism)}")
if mism["problem"] or mism["statement"] or mism["code"]:
    fails.append(f"rebuilt attempts differ from Stage 1: {dict(mism)}")
if mism["now solved"] + mism["LOCAL cut"] > max(2, len(pilot) // 100):
    fails.append(f"too many Stage-1 attempts now solved or cut elsewhere: {dict(mism)}")

check = [json.loads(l) for l in open(os.path.join(args.stage1, "compile_check.jsonl"), encoding="utf-8")]
check = [o for o in check if o["attempt"] in orig]
flips = sum(bool(orig[o["attempt"]]["complete"]) != o["complete"] for o in check)
print(f"{len(check)} compile-check originals in this set; verdict flips: {flips}")
if flips:
    fails.append(f"{flips} compile-check originals changed verdict")

if fails and not args.skip_checks:
    print("STAGE2_CHECK_FAILED:\n  " + "\n  ".join(fails))
    sys.exit(3)
print("STAGE2_CHECK_OK" if not fails else "checks failed but skipped (--skip-checks): " + "; ".join(fails))

# --- selection ------------------------------------------------------------------------------------
rng = np.random.default_rng(args.seed)
skip_all = collections.Counter()
all_problems, per_problem, selected = {}, {}, []
for p in sorted(by_p):
    recs = sorted(by_p[p], key=lambda r: r["attempt"])
    succ = sum(r["complete"] for r in recs)
    info = {"rate": succ / len(recs), "attempts": len(recs), "successes": succ,
            "fresh_mean_tokens": float(np.mean([r["output_len"] for r in recs])),
            "fresh_mean_prompt": float(np.mean([r["prompt_len"] for r in recs])),
            "split": recs[0]["split"], "hit_limit": sum(r["hit_limit"] for r in recs)}
    all_problems[p] = info
    if succ > args.max_successes:
        continue
    pool, skip = [], collections.Counter()
    for r in recs:
        cut, why = local_cut(r)
        if cut is None:
            skip[why] += 1
        else:
            pool.append((r, cut))
    skip_all.update(skip)
    pick = sorted(rng.choice(len(pool), size=min(args.per_problem, len(pool)), replace=False)) if pool else []
    for i in pick:
        r, cut = pool[i]
        selected.append({"attempt": r["attempt"], "problem": p, "group": "new65", "split": r["split"],
                         "ids_file": os.path.relpath(os.path.join(REPO, r["ids_file"]), os.path.join(args.work, "data")),
                         "lean4_code": lean4_code[p], "orig_code": r["code"],
                         "kind": kind(r["first_error"]["data"]), "error_msg": r["first_error"]["data"],
                         "error_line": r["first_error"]["line"], "prompt_len": r["prompt_len"],
                         "output_len": r["output_len"], "cut_local": cut, "cut_back": None,
                         "stratum": "none", "feedback_ok": False})
    # high/low as the simulator expects them: one stratum ("low" = not high) holding every eligible attempt
    per_problem[p] = {**info, "eligible": len(pool), "high": 0, "low": len(pool), "selected": len(pick),
                      "skipped": dict(skip)}

out = os.path.join(args.work, "data")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "pilot_attempts.jsonl"), "w", encoding="utf-8") as fh:
    for a in selected:
        fh.write(json.dumps(a, ensure_ascii=False) + "\n")
never = [p for p, v in per_problem.items() if v["successes"] == 0]
meta = {"stage": 2, "args": vars(args), "n_selected": len(selected), "problems": per_problem,
        "all_problems": all_problems, "skipped": dict(skip_all), "never_solved": never,
        "checks": {"success_diff_vs_helios": diffs, "pilot_mismatches": dict(mism), "compile_check_flips": flips,
                   "failed": fails}}
json.dump(meta, open(os.path.join(out, "selection.json"), "w"), indent=1)

print(f"\n{len(per_problem)} Stage-2 problems (at most {args.max_successes}/256 solved), {len(never)} never solved; "
      f"{len(selected)} attempts selected; skipped failures: {dict(skip_all)}")
for p, v in per_problem.items():
    print(f"  {p:18} {v['split']:5} solved {v['successes']}/256  LOCAL-repairable {v['eligible']:3}  -> {v['selected']}")
n_samp = 4 * len(selected)
print(f"budget at 4 samples: {n_samp} LOCAL samples, about {n_samp * 1.5 / 1e3:.0f}-{n_samp * 3 / 1e3:.0f}M new tokens")
print("CHOOSE_OK")
