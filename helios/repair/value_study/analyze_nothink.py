"""No-thinking against thinking fresh attempts on all targets: successes per output token, problem bootstrap, by difficulty.
  python analyze_nothink.py --data <dir> --samples 32 [--alpha 0.2523]"""
import argparse, collections, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--samples", type=int, default=32); ap.add_argument("--alpha", type=float, default=.2523); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
J = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
E = {e["attempt"]: e for e in J(f"{a.data}/attempts.jsonl")}; R = J(f"{a.data}/compiled.jsonl"); th = json.load(open(f"{a.data}/thinking.json")); df = json.load(open(f"{a.data}/difficulty.json"))
arms = sorted({r["arm"] for r in R}); assert all(sum(r["arm"] == x for r in R) == a.samples * len(E) for x in arms), "incomplete"
prob = {e["target"]: e["problem"] for e in E.values()}
A = {x: collections.defaultdict(lambda: [0, 0., 0.]) for x in arms}
for r in R: y = A[r["arm"]][E[r["attempt"]]["target"]]; y[0] += r["complete"]; y[1] += r["new_tokens"]; y[2] += r["prompt_len"]
def run(T, label):
    PR = sorted({prob[t] for t in T}); ix = {p: i for i, p in enumerate(PR)}; W = np.random.default_rng(0).multinomial(len(PR), np.ones(len(PR)) / len(PR), size=a.boot)
    def sums(get):
        S, C = np.zeros(len(PR)), np.zeros(len(PR))
        for t in T: s, c = get(t); S[ix[prob[t]]] += s; C[ix[prob[t]]] += c
        return S, C
    print(f"\n{label}: {len(T)} targets, {len(PR)} problems")
    for al in (0., a.alpha):
        St, Ct = sums(lambda t: (th[t][1], th[t][2] + al * th[t][3]))
        for x in arms:
            S, C = sums(lambda t: (A[x][t][0], A[x][t][1] + al * A[x][t][2])); lr = lambda s, c, s2, c2: np.log((s + .5) / c) - np.log((s2 + .5) / c2)
            B = lr(W @ S, W @ C, W @ St, W @ Ct); e = np.exp(lr(S.sum(), C.sum(), St.sum(), Ct.sum())); q = np.exp(np.percentile(B[np.isfinite(B)], [2.5, 97.5]))
            print(f"  {x:10} prompts x{al:<6}: {S.sum() / C.sum() * 1e6:7.1f}/Mtok vs thinking {St.sum() / Ct.sum() * 1e6:6.1f}  ratio {e:.2f} 95% CI [{q[0]:.2f}, {q[1]:.2f}]  per sample {S.sum() / (a.samples * len(T)):.3f} vs {St.sum() / (8 * len(T)):.3f}")
T = sorted(prob); run(T, "ALL TARGETS (secondary to E1, reported in full)")
for nm, f in (("HARD (a0-a7 rate below 0.25)", lambda d: d < .25), ("EASIER", lambda d: d >= .25)): run([t for t in T if f(df[t])], nm)
