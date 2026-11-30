"""Analysis and decision of PLAN.md (E1). Written before any outcome existed; refuses incomplete data.
  python analyze.py --data <dir> --samples 4 [--alpha 0.2523] [--arms ...] [--boot 10000]
Ratios: successes per token of arm X over arm Y on the attempts both have; 0.5 is added to both success counts so that a
bootstrap sample without successes stays finite. Bootstrap over problems."""
import argparse, collections, json, os, re
import numpy as np
norm = lambda c: "".join(re.sub(r"--[^\n]*", "", re.sub(r"/-.*?-/", "", c or "", flags=re.S)).split())
SECONDARY = ("none", "block", "swap", "random", "feedback", "think_prefix")     # BACK over each (amendment 2)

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

def reading(p1, p2, p2_sample):
    """p1 = PREFIX/NONE, p2 = BACK/PREFIX (amendment 2)."""
    if "inconclusive" in (p1, p2): return "INCONCLUSIVE on " + " and ".join(n for n, c in (("P1", p1), ("P2", p2)) if c == "inconclusive") + f" (P1 {p1}, P2 {p2})"
    if p1 == "below": return "KEPT LINES HURT without reasoning: start from the statement"
    if p1 == "above" and p2 == "below": return "KEEP THE LINES, DROP THE THINKING" if p2_sample == "below" else "PREFIX cheaper per token, per-sample success doesn't agree: no anchor claim"
    if p1 == "above": return "BOTH HELP" if p2 == "above" else "KEEP THE LINES; failed reasoning adds nothing to them"
    if p2 == "above": return "REASONING HELPS a kept prefix; the prefix alone does not"
    return "NO-THINKING MATCHES the rest (close to NoThinking, EconProver)" if p2 == "equivalent" else "REASONING HURTS, prefix adds nothing" if p2_sample == "below" else "PREFIX cheaper than BACK, no anchor claim"

def holm(ps):
    o, m, out = sorted(ps, key=ps.get), len(ps), {}; run = 0.
    for i, k in enumerate(o): run = max(run, (m - i) * ps[k]); out[k] = min(1., run)
    return out

def primary(D):
    p1, p2, p2s = D.ratio("prefix", "none"), D.ratio("back", "prefix"), D.ratio("back", "prefix", per="sample")
    return p1, p2, p2s, reading(state(p1), state(p2), state(p2s))

def fresh_excess(rows, E, halves, D, alpha):
    ex = np.zeros(len(D.PR)); s = b = 0.
    for r in rows:
        e = E[r["attempt"]]; o = halves[f"{e['target']}|{1 - int(e['uid'].rsplit('_a', 1)[1]) // 16}"]
        v = o[1] / (o[2] + alpha * o[3]) * (r["new_tokens"] + alpha * r["prompt_len"]); ex[D.ix[e["problem"]]] += r["complete"] - v; s += r["complete"]; b += v
    return s, b, np.percentile(D.W @ ex, [2.5, 97.5])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--samples", type=int, default=4); ap.add_argument("--alpha", type=float, default=.2523)
    ap.add_argument("--boot", type=int, default=10000); ap.add_argument("--difficulty", default=""); ap.add_argument("--arms", default="none,prefix,block,back,swap,random,feedback,think_prefix"); a = ap.parse_args(); arms = a.arms.split(",")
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
    p1, p2, p2s, verdict = primary(D)
    print("\nPRIMARY (per output token)\n  P1 PREFIX/NONE : ", f(p1), "\n  P2 BACK/PREFIX : ", f(p2), "\n  P2 per sample  : ", f(p2s), "\n  P1 per sample  : ", f(D.ratio("prefix", "none", per="sample")))
    print(f"  prompts charged at {a.alpha}: P1 {f(D.ratio('prefix', 'none', a.alpha))}\n                          P2 {f(D.ratio('back', 'prefix', a.alpha))}")
    print("  BLOCK/NONE (failed reasoning, no lines):", f(D.ratio("block", "none")), "\n  BACK/BLOCK (lines given reasoning):     ", f(D.ratio("back", "block")))
    S = {x: D.ratio("back", x) for x in SECONDARY if x in arms}; H = holm({x: r["p"] for x, r in S.items()})
    print("\nSECONDARY (BACK over each, Holm over these)"); [print(f"  {x:13} {f(r)}  p {r['p']:.4f}, Holm {H[x]:.4f}") for x, r in S.items()]
    if "random" in arms:
        print(f"  RANDOM keeps a uniformly chosen number of proof lines up to the error line (mean {np.mean([r['lines_kept_before_error'] for r in A if r['arm'] == 'random']):.1f} lines before it)")
    ex = D.PR; top = np.argsort([-sum(D.T["back"][t][0] for t in D.T["back"] if D.prob[t] == p) for p in ex])[:5]; keep = [t for t in E if D.prob[t] not in {ex[i] for i in top}]
    print("\nwithout the 5 problems with most BACK successes: P1", f(D.ratio("prefix", "none", keep=keep)), "\n                                                 P2", f(D.ratio("back", "prefix", keep=keep)))
    for nm, t in (("lemma", True), ("theorem", False)):
        k = [x for x, e in E.items() if bool(re.search(r"_l\d+", e["target"])) == t]
        if k: print(f"{nm} targets: P1 {f(D.ratio('prefix', 'none', keep=k))}; P2 {f(D.ratio('back', 'prefix', keep=k))}")
    if a.difficulty:
        dv = json.load(open(a.difficulty)); print("\nBY DIFFICULTY (Phase A solve rate of the target, set before E1; hard = below 0.25)")
        for nm, t in (("hard", True), ("easier", False)):
            k = [x for x, e in E.items() if e["target"] in dv and (dv[e["target"]] < .25) == t]
            if k: print(f"  {nm} ({len(k)} failures): P1 {f(D.ratio('prefix', 'none', keep=k))}\n        P2 {f(D.ratio('back', 'prefix', keep=k))}\n        BACK/NONE {f(D.ratio('back', 'none', keep=k))}")
    if os.path.exists(f"{a.data}/fresh_halves.json"):
        hv = json.load(open(f"{a.data}/fresh_halves.json")); print("\nAGAINST FRESH (cross-fit excess, 95% CI)")
        for x in arms:
            for al in (0., a.alpha):
                s, b, ci = fresh_excess(by[x], E, hv, D, al); print(f"  {x:13} prompts x{al:<6} {s:.0f} vs {b:.1f} (ratio {s / max(b, 1e-9):.2f}) excess {s - b:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    back_none = S["none"]["ci975"][0] > 1 and H["none"] < .05
    print(f"\nREADING: {verdict}\nGATE: PREFIX beats NONE {state(p1) == 'above'}, BACK beats NONE (Holm) {back_none} -> " + ("CONTINUE: something kept from the failure beats not thinking" if state(p1) == "above" or back_none else "do not continue for ICML on this evidence"))
