"""Requests for a stage (PLAN.md): arms.jsonl (one line per attempt and arm), attempts.jsonl and, for E1, fresh_halves.json.
Runs on the cluster, no GPU. Reads fresh-run folders (input.json, to_inference_codes.json, code_compilation_repl.json).
  python prep.py --elig <pilot_attempts.jsonl> --dirs <fresh run folders> --out <dir> --stage e0 [--limit 150] [--strip-prefix B_]
"""
import argparse, collections, json, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, ".."); ROOT = os.path.abspath(os.path.join(R, "..", "..")); sys.path[:0] = [H, R]
from arms import *
from prover_funcs import code_to_compile, get_error_str
ap = argparse.ArgumentParser(); ap.add_argument("--elig", required=True); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--stage", required=True); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--model", default="Goedel-LM/Goedel-Prover-V2-8B")
ap.add_argument("--max-len", type=int, default=40960); ap.add_argument("--halves", action="store_true"); a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model); P = pieces_of(tok); suf = chat_suffix(tok)
tpl = open(f"{ROOT}/prover/template/prover/gp_seed_correction.md", encoding="utf-8").read()
E = [e for e in map(json.loads, open(a.elig, encoding="utf-8")) if e.get("cut_back") is not None]
for e in E: e.setdefault("uid", e["attempt"])      # Phase A rows have no uid: there the attempt id is the uid
stmt, comp, Q = {}, {}, {}
for d in a.dirs:
    stmt.update({t["uid"]: t["formal_statement"] for t in json.load(open(f"{d}/input.json", encoding="utf-8"))})
    for c in json.load(open(f"{d}/code_compilation_repl.json", encoding="utf-8")): assert c["name"] not in comp, "uid in two runs"; comp[c["name"]] = c
    for q in json.load(open(f"{d}/to_inference_codes.json", encoding="utf-8")): Q[q["uid"]] = {k: q.get(k) for k in ("uid", "metadata", "detailed_cost")}
cache = {}
def load(f):
    if f not in cache: cache[f] = np.load(f)["output_ids"]
    return cache[f]
ok, why = [], collections.Counter()
for e in E:
    n_stmt = stmt.get(e["target"], e["lean4_code"]).rstrip("\n").count("\n") + 1
    L, r = locate(load(e["ids_file"]), e["orig_code"], e["error_line"], n_stmt, P)
    if L is None: why[r] += 1; continue
    if (L["cut_local"], L["cut_back"]) != (e["cut_local"], e["cut_back"]): why["cut differs from the stored one"] += 1; continue
    if not L["fence"] < L["proof_start"] <= L["cut_back"]: why["bad order"] += 1; continue
    rebuilt = code_to_compile(e["lean4_code"], tok.decode(load(e["ids_file"])[L["fence"]:].tolist(), skip_special_tokens=True))[0]
    if rebuilt != e["orig_code"]: why["code not rebuilt from the fence"] += 1; continue
    ok.append({**e, "loc": L})
print(f"located {len(ok)}/{len(E)} {dict(why)}")
# independent strict check: NONE's kept text ends with the statement, nothing but comments after its ':= by'
def clean(e):
    t = tok.decode(load(e["ids_file"])[e["loc"]["fence"]:e["loc"]["proof_start"]].tolist()); m = re.sub(r"--[^\n]*|/-.*?-/", "", t, flags=re.S).rstrip()
    return bool(re.search(r":=\s*by$", m)) and len(re.findall(r"(?m)^\s*(?:theorem|lemma)\s", m)) == 1
dirty = [e["attempt"] for e in ok if not clean(e)]
print(f"strict check: {len(ok) - len(dirty)}/{len(ok)} headers end at the statement", dirty[:5])
assert not dirty, "a 'no proof yet' cut keeps proof text"
LOCATE_OK = len(ok) >= .99 * len(E)
A = build_arms(ok, a.stage)      # arms are built on all located failures, so a limited stage keeps its donors
use = ok
if a.limit:                      # one per problem per round
    by = collections.defaultdict(list); use = []
    for e in sorted(ok, key=lambda e: e["attempt"]): by[e["problem"]].append(e)
    for p in by: _r = np.random.default_rng(0); _r.shuffle(by[p])
    while len(use) < min(a.limit, len(ok)):
        for p in sorted(by):
            if by[p] and len(use) < a.limit: use.append(by[p].pop())
os.makedirs(a.out, exist_ok=True); skipped = collections.Counter(); n = collections.Counter()
with open(f"{a.out}/arms.jsonl", "w", encoding="utf-8") as fh:
    def put(e, arm, plen, **kw):
        fh.write(json.dumps({"attempt": e["attempt"], "problem": e["problem"], "target": e["target"], "arm": arm, "prompt_len": plen, **kw}, ensure_ascii=False) + "\n"); n[arm] += 1
    for e in use:
        z = np.load(e["ids_file"]); pl = len(z["prompt_ids"]); pt = tok.decode(z["prompt_ids"].tolist()); L = e["loc"]
        for arm in SPLICED:
            x = A.get((e["attempt"], arm))
            if x is None: skipped[arm + ": no donor"] += 1; continue
            put(e, arm, pl + sum(b - c for _, c, b in x["kept"]), ids_file=e["ids_file"], **x)
        text = {"think_prefix": think_prefix_prompt(pt, re.sub(r"^```lean4?\n", "", tok.decode(load(e["ids_file"])[L["fence"]:L["cut_back"]].tolist())), suf)}
        c = comp.get(e["uid"])
        errs = ((c or {}).get("compilation_result") or {}).get("errors") or []
        assert c and c["code"] == e["orig_code"], f"compile result of {e['uid']} is not this attempt's"
        text["feedback"] = feedback_prompt(pt, tok.decode(load(e["ids_file"]).tolist(), skip_special_tokens=True), get_error_str(c["code"], errs, True), tpl, suf, tok)
        for arm, t in text.items():
            k = len(tok(t, add_special_tokens=False)["input_ids"])
            if k > a.max_len * 3 // 4: skipped[arm + ": prompt too long"] += 1; continue
            put(e, arm, k, prompt=t)
json.dump({"stage": a.stage, "n": dict(n), "skipped": dict(skipped), "located": len(ok), "eligible": len(E), "why": dict(why), "used": len(use)}, open(f"{a.out}/prep.json", "w"), indent=1)
with open(f"{a.out}/attempts.jsonl", "w", encoding="utf-8") as fh: fh.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in use)
if a.halves:
    HV = {}
    for u, q in Q.items():
        t, k = u.rsplit("_a", 1); h = HV.setdefault(f"{t}|{int(k) // 16}", [0, 0, 0, 0])
        h[0] += 1; h[1] += bool(((comp.get(u) or {}).get("compilation_result") or {}).get("complete")); h[2] += q["detailed_cost"]["output_tokens"]; h[3] += q["detailed_cost"]["input_tokens"]
    json.dump(HV, open(f"{a.out}/fresh_halves.json", "w"))
print("requests per arm", dict(n), "skipped", dict(skipped)); print("PREP_OK" if LOCATE_OK else "PREP_FAILED: under 99% located"); sys.exit(0 if LOCATE_OK else 3)
