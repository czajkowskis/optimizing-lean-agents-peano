"""Compile <data>/gen_*.jsonl (arms of PLAN.md). As ../compile.py repairs, but the kept ids come from arms.jsonl.
  python compile_arms.py --data <dir> --workers 24"""
import argparse, glob, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.abspath(os.path.join(H, "..")); ROOT = os.path.abspath(os.path.join(R, "..", "..")); sys.path[:0] = [H, R, ROOT]
from arms import SPLICED, kept_ids
from prover_funcs import code_to_compile
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--workers", type=int, default=24); ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B"); ap.add_argument("--chunk", type=int, default=1000)
a = ap.parse_args(); a.data = os.path.abspath(a.data); os.chdir(ROOT)
from transformers import AutoTokenizer
from lean_compiler.repl_scheduler import scheduler
tok = AutoTokenizer.from_pretrained(a.model); E = {e["attempt"]: e for e in map(json.loads, open(f"{a.data}/attempts.jsonl", encoding="utf-8"))}
K = {(r["attempt"], r["arm"]): r for r in map(json.loads, open(f"{a.data}/arms.jsonl", encoding="utf-8"))}; cache, pre = {}, {}
def load(f):
    if f not in cache: cache[f] = np.load(f)["output_ids"]
    return cache[f]
def response(g):
    k = (g["attempt"], g["arm"])
    if g["arm"] not in SPLICED: return K[k].get("prefill", "") + g["text"]
    if k not in pre: pre[k] = tok.decode(kept_ids(K[k]["kept"], load), skip_special_tokens=True)
    return pre[k] + g["text"]
out = f"{a.data}/compiled.jsonl"; done = set()
if os.path.exists(out):
    for l in open(out, encoding="utf-8"):
        try: done.add(json.loads(l)["id"])
        except (json.JSONDecodeError, KeyError): pass
first = lambda cr: min((e for e in (cr.get("errors") or []) if isinstance(e, dict) and e.get("pos")), key=lambda e: (e["pos"]["line"], e["pos"].get("column", 0)), default=None)
todo = []
with open(out, "a", encoding="utf-8") as fh:
    for f in sorted(glob.glob(f"{a.data}/gen_*.jsonl")):
        for l in open(f, encoding="utf-8"):
            try: g = json.loads(l)
            except json.JSONDecodeError: continue
            if g["id"] in done: continue
            done.add(g["id"]); code, w = code_to_compile(E[g["attempt"]]["lean4_code"], response(g))
            base = {k: g[k] for k in ("id", "attempt", "problem", "arm", "sample", "prompt_len", "new_tokens", "finish_reason")}
            if code is None: fh.write(json.dumps({**base, "complete": False, "not_compiled": w, "system_errors": None, "code": None}, ensure_ascii=False) + "\n")
            else: todo.append((base, code))
    fh.flush(); print(len(todo), "to compile", flush=True)
    for i in range(0, len(todo), a.chunk):
        ch = todo[i : i + a.chunk]; got = {r["name"]: r["compilation_result"] for r in scheduler([{"name": b["id"], "code": c} for b, c in ch], num_workers=min(a.workers, len(ch)))}
        for b, c in ch:
            cr = got.get(b["id"], {"complete": False, "system_errors": "missing from scheduler output"}); e = first(cr)
            fh.write(json.dumps({**b, "complete": bool(cr.get("complete")), "not_compiled": None, "system_errors": cr.get("system_errors"), "first_error_line": e["pos"]["line"] if e else None,
                                 "first_error": (e or {}).get("data", "")[:300] or None, "code": c}, ensure_ascii=False) + "\n")
        fh.flush(); print(f"[{min(i + a.chunk, len(todo))}/{len(todo)}]", flush=True)
print("COMPILE_OK")
