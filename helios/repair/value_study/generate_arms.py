"""Generate the arms of <data>/arms.jsonl with vLLM on one GPU. Settings as in ../generate.py; new seeds (the stage is in the id).
  python generate_arms.py --data <dir> --stage e0 --samples 2 [--arms none,prefix,...] [--shard 0 --nshards 1]"""
import argparse, glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arms import NOTHINK, SPLICED, TEXT, kept_ids, seed_of
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--stage", required=True); ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--arms", default=",".join(SPLICED + TEXT)); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B"); ap.add_argument("--max-new", type=int, default=8192); ap.add_argument("--max-len", type=int, default=40960)
ap.add_argument("--chunk", type=int, default=512); ap.add_argument("--gpu-mem", type=float, default=.9); a = ap.parse_args()
arms = a.arms.split(","); assert set(arms) <= set(SPLICED + TEXT + NOTHINK), arms
done = set()
for f in glob.glob(f"{a.data}/gen_*.jsonl"):
    for l in open(f, encoding="utf-8"):
        try: done.add(json.loads(l)["id"])
        except (json.JSONDecodeError, KeyError): pass
cache = {}
def load(f):
    if f not in cache: z = np.load(f); cache[f] = (z["prompt_ids"].tolist(), z["output_ids"])
    return cache[f]
rows = [r for r in map(json.loads, open(f"{a.data}/arms.jsonl", encoding="utf-8")) if r["arm"] in arms]
att = sorted({r["attempt"] for r in rows}); mine = set(att[a.shard :: a.nshards]); req = []
for r in rows:
    if r["attempt"] not in mine: continue
    if r["arm"] in SPLICED:
        ids = load(r["ids_file"])[0] + kept_ids(r["kept"], lambda f: load(f)[1]); assert len(ids) == r["prompt_len"], r["attempt"]
        prompt, cap = {"prompt_token_ids": ids}, min(a.max_new, a.max_len - len(ids))
    else: prompt, cap = r["prompt"], a.max_len - r["prompt_len"] if r["arm"] != "nt_fresh" else min(a.max_new, a.max_len - r["prompt_len"])
    for s in range(a.samples):
        rid = f"vs-{a.stage}|{r['attempt']}|{r['arm']}|{s}"
        if rid not in done: req.append(({"id": rid, "attempt": r["attempt"], "problem": r["problem"], "arm": r["arm"], "sample": s, "seed": seed_of(rid), "prompt_len": r["prompt_len"], "max_new": cap}, prompt))
req.sort(key=lambda x: x[0]["arm"] in TEXT + ("nt_prompt",)); print(f"{len(req)} requests to run, {len(done)} done", flush=True)
if not req: print("GENERATE_OK (nothing to do)"); raise SystemExit(0)
from vllm import LLM, SamplingParams
llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_len, enable_prefix_caching=True, gpu_memory_utilization=a.gpu_mem, seed=0)
t0, nt = time.time(), 0
with open(f"{a.data}/gen_{a.shard}.jsonl", "a", encoding="utf-8") as fh:
    for i in range(0, len(req), a.chunk):
        ch = req[i : i + a.chunk]
        outs = llm.generate([p for _, p in ch], [SamplingParams(temperature=1.0, top_p=.95, max_tokens=r["max_new"], seed=r["seed"]) for r, _ in ch], use_tqdm=False)
        for (r, _), o in zip(ch, outs):
            c = o.outputs[0]; nt += len(c.token_ids); fh.write(json.dumps({**r, "new_tokens": len(c.token_ids), "finish_reason": c.finish_reason, "text": c.text}, ensure_ascii=False) + "\n")
        fh.flush(); print(f"[{min(i + a.chunk, len(req))}/{len(req)}] {nt / (time.time() - t0):.0f} tok/s, {(time.time() - t0) / 60:.1f} min", flush=True)
print("GENERATE_OK")
