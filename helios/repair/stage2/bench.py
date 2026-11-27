"""Stage 2, part 3: measure what a LOCAL repair really costs on the GPU, with prefix caching.

The simulation of Stage 1 counted output tokens only (the paper's rule). Charging every prompt
token at the same cost as an output token made LOCAL roughly break-even. Neither is a measurement.
This job measures, on the Stage-2 attempts, with the same vLLM settings as generate.py:

  1. prefill throughput: LOCAL prompts (prompt + the model's output up to the cut) with an empty
     prefix cache and max_tokens=1 -> seconds per prompt token;
  2. decode throughput: the original prompts with a fixed 2048 new tokens (ignore_eos), minus their
     prefill -> seconds per generated token;
     alpha = (1) / (2): what one uncached prompt token costs in units of one generated token;
  3. cache hits: small groups of attempts, 4 LOCAL samples of 512 fixed new tokens each, once with
     an empty cache ("cold") and once right after prefilling prompt + the whole original output
     ("warm", as when the router repairs an attempt it has just generated). The time saved per
     sample should match (1) times the prefix length if the cache works.

Writes <out>/bench.json. The analysis uses alpha in place of the assumed 1.

Usage: python helios/repair/stage2/bench.py --data amu_work/repair_stage2/data --out amu_work/repair_stage2
"""
import argparse
import json
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B")
ap.add_argument("--n", type=int, default=128, help="attempts for the throughput tests")
ap.add_argument("--decode-tokens", type=int, default=2048)
ap.add_argument("--group", type=int, default=8, help="attempts per cache-hit group (their KV must fit in memory)")
ap.add_argument("--groups", type=int, default=6)
ap.add_argument("--max-len", type=int, default=40960)
ap.add_argument("--gpu-mem", type=float, default=0.90)
args = ap.parse_args()

attempts = [json.loads(l) for l in open(os.path.join(args.data, "pilot_attempts.jsonl"), encoding="utf-8")]
rng = np.random.default_rng(0)
attempts = [attempts[i] for i in sorted(rng.choice(len(attempts), size=min(args.n, len(attempts)), replace=False))]


def ids(a):
    z = np.load(os.path.join(args.data, a["ids_file"]))
    return z["prompt_ids"].tolist(), z["output_ids"].tolist()


from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_len, enable_prefix_caching=True,
          gpu_memory_utilization=args.gpu_mem, seed=0)


def timed(prompts, params):
    t = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    return time.perf_counter() - t, outs


one = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1, seed=0)
warmup = [{"prompt_token_ids": ids(a)[0]} for a in attempts[:8]]
timed(warmup, one)   # CUDA graphs, allocator

# 1. prefill
local = [{"prompt_token_ids": p + o[: a["cut_local"]]} for a in attempts for p, o in [ids(a)]]
llm.reset_prefix_cache()
t_pre, _ = timed(local, one)
n_pre = sum(len(x["prompt_token_ids"]) for x in local)
s_prefill = t_pre / n_pre

# 2. decode
fresh = [{"prompt_token_ids": ids(a)[0]} for a in attempts]
llm.reset_prefix_cache()
dec = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=args.decode_tokens, ignore_eos=True, seed=0)
t_dec, outs = timed(fresh, dec)
n_prompt = sum(len(x["prompt_token_ids"]) for x in fresh)
n_gen = sum(len(o.outputs[0].token_ids) for o in outs)
s_decode = max(t_dec - s_prefill * n_prompt, 1e-9) / n_gen
alpha = s_prefill / s_decode
print(f"prefill {1 / s_prefill:,.0f} tok/s over {n_pre:,} tokens; decode {1 / s_decode:,.0f} tok/s over {n_gen:,} tokens; "
      f"alpha = {alpha:.4f}", flush=True)

# 3. cache hits
rep = [SamplingParams(temperature=1.0, top_p=0.95, max_tokens=512, ignore_eos=True, seed=s) for s in range(4)]
rows = []
for g in range(args.groups):
    grp = attempts[g * args.group : (g + 1) * args.group]
    if not grp:
        break
    reqs, params, full = [], [], []
    for a in grp:
        p, o = ids(a)
        full.append({"prompt_token_ids": p + o})
        for s in range(4):
            reqs.append({"prompt_token_ids": p + o[: a["cut_local"]]})
            params.append(rep[s])
    llm.reset_prefix_cache()
    t_cold, _ = timed(reqs, params)
    llm.reset_prefix_cache()
    timed(full, [one] * len(full))   # the attempt the router has just generated: its KV is in the cache
    t_warm, _ = timed(reqs, params)
    prefix = float(np.mean([len(r["prompt_token_ids"]) for r in reqs]))
    rows.append({"cold_s": t_cold, "warm_s": t_warm, "samples": len(reqs), "mean_prefix": prefix,
                 "saved_s_per_sample": (t_cold - t_warm) / len(reqs),
                 "predicted_saving_s_per_sample": s_prefill * prefix * len(grp) / len(reqs)})
    print(f"group {g}: cold {t_cold:.2f}s, warm {t_warm:.2f}s for {len(reqs)} samples (prefix {prefix:,.0f} tokens)", flush=True)

res = {"s_per_prompt_token": s_prefill, "s_per_generated_token": s_decode, "alpha": alpha,
       "prefill_tokens": n_pre, "decode_tokens": n_gen, "n_attempts": len(attempts), "cache_groups": rows,
       "warm_over_cold": float(np.sum([r["warm_s"] for r in rows]) / np.sum([r["cold_s"] for r in rows])) if rows else None}
os.makedirs(args.out, exist_ok=True)
json.dump(res, open(os.path.join(args.out, "bench.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "cache_groups"}, indent=1))
print("BENCH_OK")
