"""Power of one planned contrast of value_study/PLAN.md: BACK against another arm on the same failures. No GPU.

Problem and attempt spread come from the Stage 1 BACK outcomes (repair/compiled.jsonl), rescaled to R1's 12.3% BACK
success and 1,424 tokens per repair. Problem rates are capped at 0.35 so that no arm's rate is clipped (clipping one arm
biases the null). The other arm is `tr` times as long (1.0: above it, rates would be clipped); `adv` is BACK's true advantage in successes per token.
  uv run --no-project --with numpy python helios/repair/value_study/power_contrast.py
"""
import collections, json, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
R = [r for r in map(json.loads, open(os.path.join(ROOT, "repair", "compiled.jsonl"), encoding="utf-8")) if r["arm"] == "back"]
pa = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R: pa[r["problem"]][r["attempt"]].append(bool(r["complete"]))
m, num, den = [], 0.0, 0.0
for a in pa.values():
    k = np.array([sum(v) for v in a.values()]); mu = k.sum() / (4 * len(k)); m.append(mu)
    if 0 < mu < 1 and len(k) > 2:
        num += len(k) * (np.var(k / 4, ddof=1) - mu * (1 - mu) / 4); den += len(k) * mu * (1 - mu) * .75
rho = num / den
m = np.array(m); s = .123 / m.mean()
for _ in range(50): s *= .123 / np.minimum(m * s, .35).mean()     # rescale so the capped mean is 12.3%
m = np.minimum(m * s, .35)
print(f"{len(m)} problems, capped rates mean {m.mean():.3f} max {m.max():.2f}, zero-rate problems {(m == 0).sum()}, within-problem attempt ICC {rho:.2f}")

def sim(adv, nprob, natt, share, sd=.3, tr=1.0, ns=4, nexp=400, seed=1):
    rng = np.random.default_rng(seed); hi = lo = eq = 0; est, hw = [], []
    c = (1 - rho) / rho
    for _ in range(nexp):
        mu = rng.choice(m, nprob); het = np.exp(np.clip(rng.normal(0, sd, nprob), -.6, .6)); het /= het.mean()
        S = np.zeros((2, nprob)); T = np.zeros((2, nprob))
        for i in range(nprob):
            if mu[i] > 0:
                mo = mu[i] * tr / adv * het[i]
                pb, po = rng.beta(mu[i] * c, (1 - mu[i]) * c, natt), rng.beta(mo * c, (1 - mo) * c, natt)
                h = int(share * natt); po[:h] = np.sort(po[:h])[np.argsort(np.argsort(pb[:h]))]   # shared attempt effect, mean kept
                S[:, i] = rng.binomial(ns, pb).sum(), rng.binomial(ns, po).sum()
            for j, L in enumerate((1424, 1424 * tr)): T[j, i] = L * rng.lognormal(-.405, .9, natt * ns).sum()
        W = rng.multinomial(nprob, np.ones(nprob) / nprob, size=1000); A, B = W @ S.T, W @ T.T
        with np.errstate(all="ignore"): d = np.log((A[:, 0] / B[:, 0]) / (A[:, 1] / B[:, 1]))
        l, h_ = np.nanpercentile(d, [1.25, 98.75]); l9, h9 = np.nanpercentile(d, [5, 95])
        hi += l > 0; lo += h_ < 0; eq += l9 > -np.log(1.25) and h9 < np.log(1.25)
        est.append(np.log(S[0].sum() / T[0].sum() / (S[1].sum() / T[1].sum()))); hw.append((h_ - l) / 2)
    print(f"adv {adv:<5} problems {nprob:3} attempts/problem {natt:2} shared {share}: BACK better {hi/nexp:.2f}  worse {lo/nexp:.2f}  "
          f"equivalent within 25% {eq/nexp:.2f} | median ratio {np.exp(np.median(est)):.2f}, 97.5% CI x/{np.exp(np.median(hw)):.2f}", flush=True)

if __name__ == "__main__":
    for share in (0., .5):
        for adv in (.8, 1., 1.25, 1.5, 2.): sim(adv, 50, 27, share)
    for np_, na in ((25, 27), (100, 14)):
        for adv in (1., 1.25, 1.5): sim(adv, np_, na, .5)
