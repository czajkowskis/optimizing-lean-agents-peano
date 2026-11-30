"""Analysis and decision of PLAN.md (E1). Written before any outcome existed; refuses incomplete data.
  python analyze.py --data <dir> --samples 4 [--alpha 0.2523] [--arms ...] [--boot 10000]
Ratios: successes per token of arm X over arm Y on the attempts both have; 0.5 is added to both success counts so that a
bootstrap sample without successes stays finite. Bootstrap over problems."""
import argparse, collections, json, os, re
import numpy as np
norm = lambda c: "".join(re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", c or "", flags=re.S)).split())
SECONDARY = ("swap", "random", "feedback", "think_prefix")

class Data:
    def __init__(self, rows, problem, boot=10000, alpha=.2523):
        self.prob = problem; self.PR = sorted(set(problem.values())); self.ix = {p: i for i, p in enumerate(self.PR)}; self.alpha = alpha
        self.W = np.random.default_rng(0).multinomial(len(self.PR), np.ones(len(self.PR)) / len(self.PR), size=boot)
        self.T = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0., 0., 0]))    # arm -> attempt -> successes, output, prompt, n
        for r in rows:
            x = self.T[r["arm"]][r["attempt"]]; x[0] += bool(r["complete"]); x[1] += r["new_tokens"]; x[2] += r["prompt_len"]; x[3] += 1
    def sums(self, arm, keep, alpha):
        S, C, N = (np.zeros(len(self.PR)) for _ in range(3))
        for at in keep: x = self.T[arm][at]; i = self.ix[self.prob[at]]; S[i] += x[0]; C[i] += x[1] + alpha * x[2]; N[i] += x[3]
        return S, C, N
    def ratio(self, a, b, alpha=0., per="token", keep=None):
        k = set(self.T[a]) & set(self.T[b]); k = sorted(k & set(keep) if keep is not None else k)
        (S, C, N), (S2, C2, N2) = self.sums(a, k, alpha), self.sums(b, k, alpha); D, D2 = (C, C2) if per == "token" else (N, N2)
        lr = lambda s, d, s2, d2: np.log((s + .5) / d) - np.log((s2 + .5) / d2)
        est = lr(S.sum(), D.sum(), S2.sum(), D2.sum())
        with np.errstate(all="ignore"): B = lr(self.W @ S, self.W @ D, self.W @ S2, self.W @ D2)
        B = B[np.isfinite(B)]; q = lambda *p: np.exp(np.percentile(B, p))
        p = min(1., 2 * min((np.sum(B <= 0) + 1) / (len(B) + 1), (np.sum(B >= 0) + 1) / (len(B) + 1)))
        return dict(est=float(np.exp(est)), ci975=q(1.25, 98.75), ci95=q(2.5, 97.5), ci90=q(5, 95), p=p, n=len(k), s=S.sum(), s2=S2.sum())

def state(r):
    """above / below / equivalent / inconclusive, from the 97.5% and 90% intervals"""
    if r["ci975"][0] > 1: return "above"
    if r["ci975"][1] < 1: return "below"
    return "equivalent" if r["ci90"][0] > .8 and r["ci90"][1] < 1.25 else "inconclusive"

def reading(c1, c2, c2_sample):
    if "inconclusive" in (c1, c2): return "INCONCLUSIVE on " + " and ".join(n for n, c in (("C1", c1), ("C2", c2)) if c == "inconclusive") + f" (C1 {c1}, C2 {c2})"
    if c1 == "below": return "KEPT PROOF LINES HURT: resample the whole block"
    if c1 == "above" and c2 == "above": return "BOTH HELP: verified progress adds to cached reasoning"
    if c1 == "above" and c2 == "below": return "REASONING IS AN ANCHOR" if c2_sample == "below" else "PREFIX cheaper per token, but per-sample success doesn't agree: no anchor claim"
    if c1 == "above" and c2 == "equivalent": return "PREFIX MATTERS, failed reasoning adds nothing to it"
    if c1 == "equivalent" and c2 == "equivalent": return "INTERCHANGEABLE: reasoning or prefix alone does as well as both"
    if c1 == "equivalent" and c2 == "below": return "REASONING HURTS AND PREFIX ADDS NOTHING TO IT" if c2_sample == "below" else "PREFIX alone cheaper per token; no anchor claim"
    if c1 == "equivalent" and c2 == "above": return "CACHED REASONING explains the gain"
    return f"C1 {c1}, C2 {c2}: no preset reading"

def holm(ps):
    o, m, out = sorted(ps, key=ps.get), len(ps), {}; run = 0.
    for i, k in enumerate(o): run = max(run, (m - i) * ps[k]); out[k] = min(1., run)
    return out

def primary(D):
    c1, c2, c2s = D.ratio("back", "block"), D.ratio("back", "prefix"), D.ratio("back", "prefix", per="sample")
    return c1, c2, c2s, reading(state(c1), state(c2), state(c2s))

def fresh_excess(rows, E, halves, D, alpha):
    ex = np.zeros(len(D.PR)); s = b = 0.
    for r in rows:
        e = E[r["attempt"]]; o = halves[f"{e['target']}|{1 - int(e['uid'].rsplit('_a', 1)[1]) // 16}"]
        v = o[1] / (o[2] + alpha * o[3]) * (r["new_tokens"] + alpha * r["prompt_len"]); ex[D.ix[e["problem"]]] += r["complete"] - v; s += r["complete"]; b += v
    return s, b, np.percentile(D.W @ ex, [2.5, 97.5])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--samples", type=int, default=4); ap.add_argument("--alpha", type=float, default=.2523)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--arms", default="none,prefix,block,back,swap,random,feedback,think_prefix"); a = ap.parse_args(); arms = a.arms.split(",")
    E = {e["attempt"]: e for e in map(json.loads, open(f"{a.data}/attempts.jsonl", encoding="utf-8"))}; A = [r for r in map(json.loads, open(f"{a.data}/arms.jsonl", encoding="utf-8")) if r["arm"] in arms]
    R = [r for r in map(json.loads, open(f"{a.data}/compiled.jsonl", encoding="utf-8")) if r["arm"] in arms]
    assert len({r["id"] for r in R}) == len(R) == a.samples * len(A), f"incomplete: {len(R)} compiled, {a.samples * len(A)} expected"
    D = Data(R, {k: e["problem"] for k, e in E.items()}, a.boot, a.alpha); by = collections.defaultdict(list)
    for r in R: by[r["arm"]].append(r)
    print(f"{len(E)} failures, {len({e['target'] for e in E.values()})} targets, {len(D.PR)} problems\n\narm            n   success  tokens  prompt  succ/Mtok  same code as the failure  distinct codes/attempt  Lean system errors")
    for x in arms:
        v = by[x]; n = len(v); tk = sum(r["new_tokens"] for r in v); codes = collections.defaultdict(set)
        for r in v:
            if r.get("code"): codes[r["attempt"]].add(norm(r["code"]))
        print(f"{x:13}{n:6} {np.mean([r['complete'] for r in v]):8.3f} {tk / n:7.0f} {np.mean([r['prompt_len'] for r in v]):7.0f} {sum(r['complete'] for r in v) / tk * 1e6:9.1f}  "
              f"{np.mean([bool(r.get('code')) and norm(r['code']) == norm(E[r['attempt']]['orig_code']) for r in v]):20.3f} {np.mean([len(c) for c in codes.values()] or [0]):22.2f} {np.mean([bool(r.get('system_errors')) for r in v]):16.3f}")
    f = lambda r: f"{r['est']:.2f}  97.5% CI [{r['ci975'][0]:.2f}, {r['ci975'][1]:.2f}]  90% CI [{r['ci90'][0]:.2f}, {r['ci90'][1]:.2f}]  {state(r)}  ({r['s']:.0f} vs {r['s2']:.0f} on {r['n']} failures)"
    c1, c2, c2s, verdict = primary(D)
    print("\nPRIMARY (per output token)\n  C1 BACK/BLOCK : ", f(c1), "\n  C2 BACK/PREFIX: ", f(c2), "\n  C2 per sample : ", f(c2s), "\n  C1 per sample : ", f(D.ratio("back", "block", per="sample")))
    print(f"  prompts charged at {a.alpha}: C1 {f(D.ratio('back', 'block', a.alpha))}\n                          C2 {f(D.ratio('back', 'prefix', a.alpha))}")
    print("  reasoning without a prefix, BLOCK/NONE:", f(D.ratio("block", "none"))); print("  prefix without reasoning, PREFIX/NONE: ", f(D.ratio("prefix", "none")))
    S = {x: D.ratio("back", x) for x in SECONDARY if x in arms}; H = holm({x: r["p"] for x, r in S.items()})
    print("\nSECONDARY (BACK over each, Holm over these)"); [print(f"  {x:13} {f(r)}  p {r['p']:.4f}, Holm {H[x]:.4f}") for x, r in S.items()]
    if "random" in arms:
        late = {r["attempt"] for r in A if r["arm"] == "random" and r.get("after_error")}; early = {r["attempt"] for r in A if r["arm"] == "random"} - late
        for nm, k in (("cut at or before the error", early), ("cut after the error", late)): print(f"  random, {nm}: {f(D.ratio('back', 'random', keep=k))}" if k else f"  random, {nm}: none")
    ex = D.PR; top = np.argsort([-sum(D.T["back"][t][0] for t in D.T["back"] if D.prob[t] == p) for p in ex])[:5]; keep = [t for t in E if D.prob[t] not in {ex[i] for i in top}]
    print("\nwithout the 5 problems with most BACK successes: C1", f(D.ratio("back", "block", keep=keep)), "\n                                                 C2", f(D.ratio("back", "prefix", keep=keep)))
    for nm, t in (("lemma", True), ("theorem", False)):
        k = [x for x, e in E.items() if bool(re.search(r"_l\d+", e["target"])) == t]
        if k: print(f"{nm} targets: C1 {f(D.ratio('back', 'block', keep=k))}; C2 {f(D.ratio('back', 'prefix', keep=k))}")
    gate_fresh = None
    if os.path.exists(f"{a.data}/fresh_halves.json"):
        hv = json.load(open(f"{a.data}/fresh_halves.json")); print("\nAGAINST FRESH (cross-fit excess, 95% CI)")
        for x in arms:
            for al in (0., a.alpha):
                s, b, ci = fresh_excess(by[x], E, hv, D, al); print(f"  {x:13} prompts x{al:<6} {s:.0f} vs {b:.1f} (ratio {s / max(b, 1e-9):.2f}) excess {s - b:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")
                if x == "back" and al: gate_fresh = ci[0] > 0
    res = [state(c1) != "inconclusive", state(c2) != "inconclusive"]
    print(f"\nREADING: {verdict}\nGATE: C1 resolved {res[0]}, C2 resolved {res[1]}, BACK beats FRESH with prompts charged {gate_fresh} -> " + ("CONTINUE for ICML" if any(res) and gate_fresh else "do not continue for ICML on this evidence"))
