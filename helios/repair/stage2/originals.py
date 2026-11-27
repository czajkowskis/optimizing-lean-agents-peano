"""Stage 2, part 1: rebuild and recompile the original whole-proof attempts that came with the clone.

Stage 1 chose its attempts from the Helios results (verdicts, Lean errors), which are not on the
cluster. Stage 2 rebuilds them from what is: the stored token ids of the 65 'new65' problems x 256
attempts (amu_data/token_ids/putnam85_rest_wp_8b). For each attempt it
  * decodes the prompt and finds the problem (the theorem name in the prompt),
  * decodes the output and builds the code exactly as the prover did
    (prover_funcs.code_to_compile: last ```lean4 block -> statement check -> import filter),
  * compiles it with the prover's Lean REPL scheduler,
and appends one line per attempt to <out>/originals_<shard>.jsonl. Resumable: a rerun skips
attempts already there. choose.py (this folder) checks the result against Stage 1 before using it.

Usage (one CPU job per shard, from the repository root, Lean built):
  python helios/repair/stage2/originals.py --out amu_work/repair_stage2 --shard 0 --nshards 4 --workers 32
  python helios/repair/stage2/originals.py ... --no-compile     # decode and build only (offline test)
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPAIR = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(REPAIR, "..", ".."))
sys.path.insert(0, REPAIR)
from prover_funcs import code_to_compile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ids", default=os.path.join(REPO, "amu_data", "token_ids", "putnam85_rest_wp_8b"))
ap.add_argument("--out", required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--chunk", type=int, default=500, help="proofs per scheduler call (progress is saved after each)")
ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B", help="for the tokenizer")
ap.add_argument("--limit", type=int, default=0, help="only the first N attempts of this shard (testing)")
ap.add_argument("--no-compile", action="store_true", help="decode and build only; write the codes, compile nothing")
args = ap.parse_args()

MAX_LEN = 40960   # context of the original run; an attempt this long was cut off by the limit

problems = {}
for l in open(os.path.join(REPO, "dataset", "putnam_rewrite_solved.jsonl"), encoding="utf-8"):
    r = json.loads(l)
    # the prover's own rewrite of the statement (prover/components/prover.py), as in to_inference_codes.json
    problems[r["problem_id"]] = {"lean4_code": r["lean4_code"].split(":= by")[0] + ":= by sorry",
                                 "stmt_lines": r["formal_statement"].rstrip("\n").count("\n") + 1}
split_txt = open(os.path.join(REPO, "dataset", "putnam_rewrite_solved_train_test_split.txt"), encoding="utf-8").read()
TRAIN = set(re.findall(r"putnam_\w+", split_txt.split("Test")[0]))

files = sorted(glob.glob(os.path.join(args.ids, "*.npz")))
files = [f for f in files if not f.endswith(".stats.npz")][args.shard :: args.nshards]
if args.limit:
    files = files[: args.limit]

os.makedirs(args.out, exist_ok=True)
out_path = os.path.join(args.out, f"originals_{args.shard}.jsonl")
done = set()
if os.path.exists(out_path):
    for l in open(out_path, encoding="utf-8"):
        try:
            done.add(json.loads(l)["attempt"])
        except (json.JSONDecodeError, KeyError):
            pass   # a line cut off by a time limit; that attempt is redone
files = [f for f in files if os.path.basename(f)[:-4] not in done]
print(f"shard {args.shard}/{args.nshards}: {len(files)} attempts to do, {len(done)} already done", flush=True)
if not files:
    print("ORIGINALS_OK (nothing to do)")
    raise SystemExit(0)

from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.model)


def build(f):
    z = np.load(f)
    prompt_ids, output_ids = z["prompt_ids"].tolist(), z["output_ids"].tolist()
    names = re.findall(r"theorem (putnam_\w+)", tok.decode(prompt_ids, skip_special_tokens=True))
    pid = names[0] if names else None
    rec = {"attempt": os.path.basename(f)[:-4], "problem": pid, "split": "train" if pid in TRAIN else "test",
           "ids_file": os.path.relpath(f, REPO).replace(os.sep, "/"),
           "prompt_len": len(prompt_ids), "output_len": len(output_ids),
           "hit_limit": len(prompt_ids) + len(output_ids) >= MAX_LEN - 8}
    if pid not in problems:
        return {**rec, "complete": False, "not_compiled": "problem not found in the dataset"}, None
    code, why = code_to_compile(problems[pid]["lean4_code"], tok.decode(output_ids, skip_special_tokens=True))
    if code is None:
        return {**rec, "complete": False, "not_compiled": why}, None
    return rec, code


def first_positioned_error(cr):
    errs = [e for e in (cr.get("errors") or []) if isinstance(e, dict) and (e.get("pos") or {}).get("line")]
    if not errs:
        return None
    e = min(errs, key=lambda e: (e["pos"]["line"], e["pos"].get("column", 0)))
    return {"line": e["pos"]["line"], "column": e["pos"].get("column", 0), "data": (e.get("data") or "")[:300]}


if not args.no_compile:
    os.chdir(REPO)   # the scheduler's Lean workspace path ("mathlib4/") is relative to the repo root
    from lean_compiler.repl_scheduler import scheduler  # noqa: E402

with open(out_path, "a", encoding="utf-8") as fh:
    for i in range(0, len(files), args.chunk):
        built = [build(f) for f in files[i : i + args.chunk]]
        todo = [(r, c) for r, c in built if c is not None]
        got = {}
        if todo and not args.no_compile:
            res = scheduler([{"name": r["attempt"], "code": c} for r, c in todo], num_workers=min(args.workers, len(todo)))
            got = {x["name"]: x["compilation_result"] for x in res}
        for r, c in built:
            if c is not None:
                cr = got.get(r["attempt"], {"complete": False, "system_errors": "not compiled (--no-compile)" if args.no_compile
                                            else "missing from scheduler output"})
                r = {**r, "complete": bool(cr.get("complete")), "not_compiled": None,
                     "system_errors": cr.get("system_errors"), "first_error": first_positioned_error(cr), "code": c}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[{min(i + args.chunk, len(files))}/{len(files)}] done", flush=True)
print("ORIGINALS_OK")
