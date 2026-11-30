"""Splicer checks on the real Stage 1 attempts (872, local): positions, boundaries, prompts. No GPU, no Lean.
  HF_HUB_OFFLINE=1 uv run --no-project --with numpy --with transformers --with jinja2 python helios/repair/value_study/test_arms.py"""
import collections, json, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(H, ".."); ROOT = os.path.abspath(os.path.join(R, "..", "..")); sys.path[:0] = [H, R]
from arms import *
from prover_funcs import code_to_compile
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Goedel-LM/Goedel-Prover-V2-8B"); P = pieces_of(tok)
D = os.path.join(R, "data"); E = [json.loads(l) for l in open(f"{D}/pilot_attempts.jsonl", encoding="utf-8")]
ns = {r["problem_id"]: r["formal_statement"].rstrip("\n").count("\n") + 1 for r in map(json.loads, open(f"{ROOT}/dataset/putnam_rewrite_solved.jsonl", encoding="utf-8"))}
cache = {}
def load(f):
    if f not in cache: cache[f] = np.load(f"{D}/{f}")["output_ids"]
    return cache[f]
C = collections.Counter(); why = collections.Counter(); how = collections.Counter(); ok = []
# Stage 1 files don't store the error line number. The mapped line is found from cut_local, then passed back as err_line.
for e in E:
    e["target"] = e["problem"]; ids = load(e["ids_file"]); n_stmt = ns[e["problem"]]; code = e["orig_code"].split("\n"); found = None; why2 = None
    for ln in range(n_stmt + 1, len(code) + 1):
        L, r = locate(ids, e["orig_code"], ln, n_stmt, P)
        if L and L["cut_local"] == e["cut_local"]: found = L; break
        if L is None and r and ("helper" in r or "proof start" in r or "':= by'" in r or "BACK cut before" in r): why2 = r
    if not found: why[why2 or r or "no line reproduces cut_local"] += 1; continue
    e["loc"] = found; ok.append(e)
    C["cut_back equal"] += found["cut_back"] == e["cut_back"]
print(f"located {len(ok)}/{len(E)} {dict(why)}; cut_back equals the stored one on {C['cut_back equal']}/{len(ok)}")
A = build_arms(ok, "test"); A2 = build_arms(ok, "test"); assert A == A2, "not deterministic"
print("requests per arm", dict(collections.Counter(a for _, a in A)))
txt = {}
for e in ok:
    n, L = e["attempt"], e["loc"]; ids = load(e["ids_file"])
    t = {a: tok.decode(kept_ids(A[n, a]["kept"], load)) for a in SPLICED if (n, a) in A}
    C["back ids identical to old prompt"] += kept_ids(A[n, "back"]["kept"], load) == ids[: e["cut_back"]].tolist()
    C["order fence<start<=back<local"] += L["fence"] < L["proof_start"] <= L["cut_back"] < L["cut_local"]
    C["block + rest == back"] += t["back"].startswith(t["block"]) and t["back"].endswith(t["prefix"][len(t["none"]):])
    C["none/prefix start with the fence"] += t["none"].startswith("```lean4\n") and t["prefix"].startswith("```lean4\n")
    C["kept text ends with newline"] += all(x.endswith("\n") for x in t.values())
    C["none keeps the theorem header"] += bool(re.search(r"theorem\s+" + e["problem"], t["none"]))
    C["block has no proof line"] += t["none"].rstrip().endswith((":= by", ":=by", "by", ":="))
    whole = tok.decode(ids.tolist(), skip_special_tokens=True)
    # continuing PREFIX, NONE, BLOCK and BACK with the model's own original tokens must rebuild the original code
    for a, cut in (("none", "proof_start"), ("prefix", "cut_back"), ("block", "proof_start"), ("back", "cut_back")):
        C[f"own continuation rebuilds code: {a}"] += code_to_compile(e["lean4_code"], tok.decode(kept_ids(A[n, a]["kept"], load) + ids[L[cut]:].tolist(), skip_special_tokens=True))[0] == e["orig_code"]
    if (n, "swap") in A:
        C["swap n"] += 1; d = A[n, "swap"]["donor"]; C["swap donor same target, other attempt"] += d != n
        C["swap ends like prefix"] += t["swap"].endswith(t["prefix"])
        C["own continuation rebuilds code: swap"] += code_to_compile(e["lean4_code"], tok.decode(kept_ids(A[n, "swap"]["kept"], load) + ids[L["cut_back"]:].tolist(), skip_special_tokens=True))[0] == e["orig_code"]
    if (n, "random") in A: C["random n"] += 1; C["random cut after error"] += A[n, "random"]["kept"][0][2] > L["cut_local"]
for k, v in C.items(): print(f"  {k}: {v}" + ("" if k in ("swap n", "random n", "random cut after error") else f" of {C['swap n'] if k.startswith('swap') or k.endswith('swap') else len(ok)}"))
suf = chat_suffix(tok); tpl = open(f"{ROOT}/prover/template/prover/gp_seed_correction.md", encoding="utf-8").read(); n = same = th = 0
for e in ok:
    if not e["feedback_ok"]: continue
    ids = np.load(f"{D}/{e['ids_file']}"); pt = tok.decode(ids["prompt_ids"].tolist()); n += 1
    m = re.search(r"Following is the compilation error message, where we use <error></error> to signal the position of the error\.\n\n(.*)\n\nBefore producing the Lean 4 code to formally prove the given theorem, provide a detailed analysis", e["feedback_prompt"], re.S)
    out = tok.decode(ids["output_ids"].tolist(), skip_special_tokens=True)
    same += feedback_prompt(pt, out, m.group(1), tpl, suf, tok) == e["feedback_prompt"]
    th += think_prefix_prompt(pt, "X", suf).endswith(suf)
print(f"FEEDBACK prompt equals Stage 1's: {same}/{n}; THINK+PREFIX prompt well formed: {th}/{n}; chat suffix {suf!r}")
L = np.array([[e["loc"]["fence"], e["loc"]["proof_start"] - e["loc"]["fence"], e["loc"]["cut_back"] - e["loc"]["proof_start"]] for e in ok])
print("mean tokens: reasoning %.0f, fence to proof start %.0f, kept proof prefix %.0f" % tuple(L.mean(0)))

st = {r["problem_id"]: r["formal_statement"] for r in map(json.loads, open(f"{ROOT}/dataset/putnam_rewrite_solved.jsonl", encoding="utf-8"))}
nt = sum(re.search(r":=\s*by\n$", nt_header(s)) is not None and "sorry" not in nt_header(s) and nt_header(s).startswith("import Mathlib") for s in st.values()); print(f"no-thinking headers end with ':= by': {nt}/{len(st)}")
