"""No-thinking fresh attempts on ALL targets of the fresh-run folders (PLAN.md, amendment 2), and the targets' difficulty.
Writes arms.jsonl, attempts.jsonl, thinking.json (Phase A attempts a8-a15 per target) and difficulty.json (solve rate of a0-a7).
  python prep_nothink.py --dirs <fresh run folders> --out <dir> [--model ...]"""
import argparse, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from arms import *
ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B"); a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model); suf = chat_suffix(tok); T, n = {}, 0; os.makedirs(a.out, exist_ok=True)
for d in a.dirs:
    st = {t["uid"]: t["formal_statement"] for t in json.load(open(f"{d}/input.json", encoding="utf-8"))}; comp = {c["name"]: c["compilation_result"] for c in json.load(open(f"{d}/code_compilation_repl.json", encoding="utf-8"))}
    for q in json.load(open(f"{d}/to_inference_codes.json", encoding="utf-8")):
        t, k = q["uid"].rsplit("_a", 1); x = T.setdefault(t, {"problem": q["metadata"]["origin_problem_id"], "lean4_code": q["lean4_code"], "st": st[t], "ids": q["detailed_cost"]["token_ids_file"], "rows": {}})
        x["rows"][int(k)] = (bool((comp.get(q["uid"]) or {}).get("complete")), q["detailed_cost"]["output_tokens"], q["detailed_cost"]["input_tokens"])
bad = [t for t, x in T.items() if sorted(x["rows"]) != list(range(16))]; assert not bad, f"not 16 attempts: {bad[:3]}"
th, df = {}, {}
with open(f"{a.out}/arms.jsonl", "w", encoding="utf-8") as fh, open(f"{a.out}/attempts.jsonl", "w", encoding="utf-8") as fa:
    for t, x in sorted(T.items()):
        r = x["rows"]; df[t] = float(np.mean([r[k][0] for k in range(8)])); th[t] = [8, sum(r[k][0] for k in range(8, 16)), sum(r[k][1] for k in range(8, 16)), sum(r[k][2] for k in range(8, 16))]
        pt = tok.decode(np.load(x["ids"])["prompt_ids"].tolist())
        for arm, (p, pre) in nt_prompts(pt, x["st"], suf).items():
            fh.write(json.dumps({"attempt": t + "_nt", "problem": x["problem"], "target": t, "arm": arm, "prompt": p, "prefill": pre, "prompt_len": len(tok(p, add_special_tokens=False)["input_ids"])}, ensure_ascii=False) + "\n"); n += 1
        fa.write(json.dumps({"attempt": t + "_nt", "target": t, "problem": x["problem"], "lean4_code": x["lean4_code"], "orig_code": ""}, ensure_ascii=False) + "\n")
json.dump(th, open(f"{a.out}/thinking.json", "w")); json.dump(df, open(f"{a.out}/difficulty.json", "w"))
print(f"{len(T)} targets, {len({x['problem'] for x in T.values()})} problems, {n} requests; hard (<0.25) {sum(v < .25 for v in df.values())} targets; thinking a8-a15: {sum(v[1] for v in th.values())} of {8 * len(th)} solved")
print("PREP_NOTHINK_OK")
