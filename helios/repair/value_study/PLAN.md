# What is a failed proof worth? Experiment plan (2026-11-29, DRAFT, nothing run)

Freeze this file (commit it, with the date) before the first E1 sample is generated. Later changes go into dated amendments. Literature and positioning: [../LITERATURE.md](../LITERATURE.md).

## Question

When a proof fails, a resumed attempt keeps two things: **reasoning**, which nothing has checked, and a **proof prefix**, which Lean has accepted. Which of them makes resuming about three times as token-efficient as a fresh attempt (3.08 in Phase B, 3.04 in R1)?

- **RQ1.** Does the verified prefix add value beyond the kept reasoning? (BACK against BLOCK)
- **RQ2.** Is the failed reasoning an asset or an anchor? (BACK against PREFIX)
- **RQ3.** Does it matter that the reasoning is this attempt's own, and that the cut is where Lean says? (SWAP, RANDOM)
- **RQ4.** Do the answers hold for other provers and problems?

## Arms

"Fence" is the start of the final ` ```lean4 ` block. "Proof start" is the first proof line after the statement. "BACK cut" is 3 matched proof lines before Lean's first error, as in R1. Everything is spliced from stored token ids, so nothing is re-tokenized.

> **Amendment 2 (2026-11-30) replaces the primary contrasts, RANDOM and adds the no-thinking baseline. See the end of this file.**

**Core 2x2.** No arm writes new reasoning first, so lengths are similar.

| | Cut at proof start (no prefix) | Cut at BACK (verified prefix) |
|---|---|---|
| **No reasoning** | **NONE**: prompt + fence..proof start | **PREFIX**: prompt + fence..BACK cut |
| **Own failed reasoning** | **BLOCK**: prompt + output up to proof start | **BACK**: prompt + output up to BACK cut |

**Controls and baselines**

| Arm | What is kept | Question |
|---|---|---|
| SWAP | Reasoning of another failed attempt at the same target, then this attempt's fence..BACK cut | Is it this reasoning? |
| RANDOM | Own output up to a proof line at a relative position drawn from other attempts' BACK cuts (may lie after the error) | Is it Lean's location? |
| FRESH | Nothing (existing attempts, cross-fit) | External baseline |
| FEEDBACK | Correction prompt with the failed proof and Lean's error | Does showing the failure anchor? |
| THINK+PREFIX | Partial proof in the prompt, new reasoning | Does new reasoning beat the failed one? |

**NONE and PREFIX are prefills the model may never have seen.** If they do badly, part of that may be the format and not the missing reasoning. E0 checks this; THINK+PREFIX is the second look at RQ2.

Not called "verified" without care: Lean checked the lines before the first error, but the kept lines may include an unfinished `have` or case.

## Metrics

1. **Primary:** log ratio of successes per output token between two arms on the same failures. Ratios pool over failures; 97.5% intervals (two co-primary contrasts) from a bootstrap over problems.
2. **Reported with every primary:** the same with prompt tokens charged at alpha (0.2523 for Goedel-8B; measured again for every model with `stage2/bench.py`) and **per-sample success**. RQ2 is about information, so per-sample success must agree in sign before "anchor" is claimed.
3. **Against FRESH:** R1's cross-fit excess (failure from one half, fresh rate from the other).
4. **Mechanism:** share of continuations that repeat the failed line or block verbatim, distinct proofs per attempt, results by error kind, lemma and theorem targets, and proof length.
5. No cost AUC as a test (it passes about 90% of null cases here: [lemma_pilot/PLAN.md](../lemma_pilot/PLAN.md), Amendment 2).

## Hypotheses and what each result means (set now)

Two co-primary contrasts, each two-sided at 97.5%: **C1 = BACK / BLOCK**, **C2 = BACK / PREFIX**.

| C1 | C2 | Reading |
|---|---|---|
| above 1 | above 1 | Both help: verified progress adds to cached reasoning |
| above 1 | below 1 (and per sample) | Keep the proof, drop the thinking: failed reasoning is an anchor |
| above 1 | equivalent | The prefix is what matters; the failed reasoning adds nothing to it |
| equivalent | above 1 | The gain is cached reasoning; close to Fractured Sampling, weak for ICML |
| equivalent | equivalent | Interchangeable: reasoning or prefix alone does as well as both |
| equivalent | below 1 (and per sample) | Reasoning hurts and the prefix adds nothing to it |
| below 1 | any | Even the kept proof lines hurt: resample the whole block |
| interval contains 1 and is not equivalent | | **Inconclusive**, not "no difference" |

**Equivalent** means the 90% interval lies within 0.80 to 1.25. SWAP, RANDOM, FEEDBACK and THINK+PREFIX are secondary, Holm-corrected over those four contrasts against BACK. Everything else is descriptive.

## Data: development and confirmation split

| Use | Failures | Seen so far |
|---|---|---|
| **E0 (development)** | Phase A failures (793 LOCAL-eligible, 662 BACK-eligible) | LOCAL and BACK outcomes seen |
| **E1 (confirmation)** | R1's 1,340 BACK-eligible Phase B failures (85 targets, 50 problems) | BACK outcomes seen, all other arms new |

**BACK is drawn again with new seeds in E1**, in the same run as the other arms. The old R1 draws are not used in C1 or C2. FRESH rates are Phase B's, cross-fit. SWAP uses only targets with at least two failures and is compared with BACK on those.

Honest limit: E1's failures come from the same targets, problems and model as Phase B. It tests a new question there, not generality. That is E3 and E4.

## Power (`power_contrast.py`)

50 problems, 27 failures each, 4 samples, two-sided 97.5%. Spread from Stage 1's BACK outcomes, rescaled to R1's success rate; success rates capped at 0.35. Share of 400 simulated experiments (about ±2.5 to 5 points):

| True ratio (BACK / other) | Detected | Equivalent within 25% |
|---|---|---|
| 1.0 | 0.01 + 0.02 (false positives) | 0.56 |
| 1.25 | 0.56 | 0.05 |
| 1.5 | 0.97 | 0.00 |
| 2.0 | 1.00 | 0.00 |
| 0.8 | 0.61 | 0.05 |

With 25 problems: 0.33 at 1.25 and 0.77 at 1.5. So E1 settles effects of 1.5x or more, has about even odds at 1.25x, and shows equivalence only about half the time when it is true. **More problems help more than more samples.** The simulation assumes the other arm is as long as BACK and that lemma problems spread like Stage 1's, so treat it as approximate.

## Stages

Each stage needs an explicit go-ahead and its cap confirmed. At a cap, stop and ask.

### E0. Build and check (cap 6 GPU-hours)

1. Code, off GPU: the arm splicer, kept ids passed explicitly to `compile.py`, FEEDBACK prompts for lemma targets (`feedback_ok` is false there today), the analysis script. Test the analysis on synthetic data: null, C1 only, C2 only, equivalence.
2. GPU: 150 Phase A failures, one per problem per round, all arms, 2 samples.
3. **Checks (all must pass):**
   - BACK rebuilt by the new splicer equals the old prompt ids on 100%, and BLOCK differs from it only by the cut;
   - the fence is found at a token boundary on at least 99%;
   - NONE and PREFIX: at least 90% of samples close a Lean block and keep the statement;
   - Lean system errors at most 5%; recompiled originals keep their verdicts.
4. If NONE or PREFIX fails the format check, **one** repair of the prefill format is allowed, then RQ2 moves to THINK+PREFIX by amendment, before E1.
5. Outcomes on Phase A failures may be read to find bugs. They are not evidence.

### E1. The decisive 2x2, Goedel-8B (about 30-40 GPU-hours, cap 55)

1,340 failures x 4 samples x the 4 core arms, SWAP, RANDOM, FEEDBACK, THINK+PREFIX. No outcome is read before everything is compiled. R1's one BACK arm took 2.6 GPU-hours; the last two arms write full reasoning and cost about 7 each (guess).

**If the budget is tight:** 4 core arms first (about 11-16 GPU-hours), then SWAP and RANDOM, then FEEDBACK and THINK+PREFIX.

**Gate (Dec 9):** continue for ICML only if C1 or C2 is resolved (not "inconclusive") **and** BACK still beats FRESH with prompts charged at alpha. Otherwise write up for a workshop or TMLR.

### E2. Depth curve, Goedel-8B (about 11-16 GPU-hours, cap 20)

Same failures: LOCAL, BACK with k = 1 and 8, and 50% of the reasoning. Descriptive: successes per token and per sample against how much is kept.

### E3. Other provers (cap 130)

| Model | Why | State |
|---|---|---|
| DeepSeek-Prover-V2-7B | Other family | M0 passed ([SECOND_MODEL_PLAN.md](../lemma_pilot/SECOND_MODEL_PLAN.md)). About 20 GPU-hours with the 4 core arms |
| Goedel-Prover-V2-32B | Scale, same family | Not downloaded. About 65 GPU-hours (guess: 4x generation) |
| Kimina-Prover-Distill-8B | Third family, fallback for the 32B | Lean version not stated; needs its own M0 |

- All 106 Phase A targets, 32 new fresh attempts in two halves, core arms plus SWAP and RANDOM on eligible failures, cross-fit.
- **DeepSeek has two regimes, and this study needs both.** With the lemma prompt, 36 of 64 smoke attempts went straight to code (mean 1,028 tokens), so there is little reasoning to keep. With its plan-first prompt none did (4,896 tokens). Prediction, set now: C2 moves toward 1 under the lemma prompt. This doesn't change which prompt is primary in SECOND_MODEL_PLAN.md; here the plan-first prompt is primary for C1 and C2, because the question is about reasoning. Its M1 run is owned by that plan and isn't repeated here; E3 only adds arms to its failures.
- **Replicated:** same sign as E1 and 97.5% interval excluding 1, for the contrasts E1 resolved. A model that gives another sign is reported as that, not dropped.

### E4. Other problems (about 40 GPU-hours, cap 60)

One non-Putnam benchmark on the two best-understood models. First choice: the miniF2F and ProofNet problems each model solves between 1 and 24 times in 32 fresh attempts, chosen from attempts that are **not** used as the fresh baseline. At least 100 problems: power is limited by problems. Core arms only.

### E5. A setting without Lean (stretch, not costed)

Verus or Dafny with a reasoning model, core arms only. Start only if E1 is clear by Dec 9 and E3 is on schedule. First thing to drop.

**Not planned:** a learned router or restart policy (Trellis; power about 0.4 in ROUTER_PLAN.md), entropy gating, LOCAL as a main arm, claims of new solves.

## Budget and calendar

| Stage | GPU-h, estimate | Cap | When |
|---|---|---|---|
| E0 | 3 | 6 | Dec 1-4 |
| E1 | 30-40 | 55 | Dec 4-8, **gate Dec 9** |
| E2 | 11-16 | 20 | Dec 9-12 |
| E3 | 85 | 130 | Dec 9-22 |
| E4 | 40 | 60 | Dec 15 - Jan 3 |
| **Total** | **about 170-185** | **271** | **gate Jan 5** |

Rates: 5.3M generated tokens per GPU-hour and 2,200 compiled proofs per GH200 node-hour (Stage 2). They predict 3.9 for one BACK arm, R1 measured 2.6, hence the ranges. E3 and E4 are guesses until each model's smoke test. Estimated Goedel-8B rates do not carry over to the 32B.

**Gate Jan 5:** submit to ICML (abstract Jan 14, paper Jan 22) only if the resolved contrasts replicate on at least one more prover **and** on E4's benchmark, and BACK beats FRESH on them with prompts charged at alpha. Otherwise NeurIPS 2027 or TMLR.

## Threats and what is done about them

| Threat | Answer |
|---|---|
| NONE and PREFIX are odd prompts | E0 format check; THINK+PREFIX; reported as a limit |
| Cached reasoning explains everything | That is C1 and C2, not a nuisance |
| Failures were selected for an error at least 3 proof lines in | Same failures for every arm; report the share eligible per model |
| BACK outcomes on these failures were seen | New draws for BACK; BACK was fixed before R1 |
| Success rates cluster by problem | Problem bootstrap; per-problem plot; leave-out-top-5 check |
| A verdict depends on the token price | Output and alpha-charged results side by side |
| Lean timeouts count as failures | Reported per arm; rerun the analysis without them |
| An arm wins by writing `sorry` or extra axioms | `check_proofs.py` on every success, as in Phase B and R1 |
| Two co-primary and four secondary tests | 97.5% and Holm, set here |
| Assumed lemmas may be false | Same for every arm; report lemma and theorem targets apart |

## Safeguards

- One Lean preflight and `COMPILE_OK`; check `sacct` for OOM kills before reading results.
- No `uv run` in `ola-putnam20`; report cumulative GPU-hours at every status.
- Analysis scripts are finished and tested on synthetic data before the outcomes exist, and run once.
- **RANDOM is a weak placebo:** on the 872 Stage 1 attempts 42% of its cuts fall after the error, where a repair almost cannot succeed. The report splits it (cut at or before the error, and after); only the first part speaks to whether Lean's location matters.
- **Charging prompts favours PREFIX in C2 by construction:** it drops about 7,000 prompt tokens that BACK keeps (and that a warm cache would already hold). Read the charged C2 together with the uncharged one.
- The other session working in `lemma_pilot/` owns SECOND_MODEL_PLAN.md and its jobs. Nothing here edits that folder.

## E0 status (2026-11-30): code written and tested off GPU, GPU job not run

| File | Role | Tested on |
|---|---|---|
| `arms.py`, `test_arms.py` | Splicer, prompts | 872 Stage 1 attempts: all located, every stored BACK cut reproduced, the model's own tokens rebuild the original code under every spliced arm tested, FEEDBACK prompts equal Stage 1's on 857 of 857 |
| `prep.py` | Requests per stage | Mock fresh-run folder made of 146 Stage 1 attempts |
| `generate_arms.py` | vLLM | **Not run** (needs a GPU). Seeds carry the stage, so BACK is drawn anew |
| `compile_arms.py` | Lean | **Not run** (needs Lean); code building tested in `prep.py` and the mock |
| `analyze.py`, `test_analyze.py` | Decision | Synthetic worlds: right reading in 1.00 (both, anchor, prefix hurts), 0.75 (C2 only), 0.65 (C1 only, null; the rest mostly inconclusive). 60 experiments each |
| `check_e0.py`, `e0.sh` | E0 checks, job | Checks pass on the mock; shell syntax only |

The three readings with "equivalent" missing from the first draft were added after the synthetic test and before any outcome.

### E0 amendment 1 (2026-11-30, after job 27071078 failed before generating anything)

- Job 27071078 (0.09 GPU-hours): Lean check 80/80, then `prep.py` stopped because Phase A rows have no `uid`. Fixed.
- **Proof start was wrong on lemma targets.** It was placed by line counts of the stored statement, which fits whole-proof targets but not lemma targets: 209 of 662 NONE/BLOCK cuts (32%) would have kept the first proof lines. It is now found from the theorem text, and `prep.py` stops unless every NONE header ends at the statement. Real Phase A data: 662/662; Stage 1: 872/872. BACK, PREFIX, SWAP and RANDOM cuts are unchanged except that RANDOM's earliest allowed line follows the proof start.
- `prep.py` also rejects attempts with helper theorems before the main one (none in these data). No outcome was seen.

### E0 early look (2026-11-30, at the user's request, job 27076619 still compiling)

1,031 of 2,382 rows, including success counts per arm, were read before the job ended. On the 84 attempts (50 problems) with all 4 core arms compiled, 2 samples each: NONE 43/168 (150.9 per million new tokens), PREFIX 35 (167.9), BLOCK 24 (94.7), BACK 30 (146.0). Development data; no intervals computed, nothing changed in the arms or the analysis after the look.

### E0 amendment 2 (2026-11-30, before E1; after the early E0 look above and a literature check)

**Why.** The early E0 look (development data) suggested that NONE, with no thinking at all, is about as token-efficient as BACK. The literature check found that "thinking against no thinking, per token, in Lean" is already published ([NoThinking](https://arxiv.org/abs/2504.09858), [EconProver](https://aclanthology.org/2026.acl-long.2121.pdf)). EconProver also finds that CoT helps more on harder problems. So the question is now:

> **After a failed proof, what is worth keeping: the thinking or the verified lines? And does either beat a fresh attempt that skips thinking?**

"Thinking against no thinking" is **not** claimed as a contribution; it is a baseline.

**Co-primary contrasts (replace C1 and C2; two-sided 97.5%, per output token, as before):**
- **P1 = PREFIX / NONE:** do the verified lines add value when there is no reasoning?
- **P2 = BACK / PREFIX:** is the failed reasoning an asset or an anchor? (C2, unchanged)

BACK/NONE is their product, so it is not a third primary. It is **secondary, with BACK/BLOCK (old C1), SWAP, RANDOM, FEEDBACK and THINK+PREFIX**, Holm over those six. BLOCK/NONE is descriptive.

| P1 | P2 | Reading |
|---|---|---|
| above 1 | below 1 (and per sample) | **Keep the lines, drop the thinking** (strongest for us) |
| above 1 | above 1 | Both help |
| above 1 | equivalent | Keep the lines; failed reasoning adds nothing to them |
| below 1 | any | Kept lines hurt: start from the statement |
| equivalent | above 1 | Reasoning helps a kept prefix; the prefix alone does not |
| equivalent | equivalent | No-thinking matches the rest: close to NoThinking and EconProver. Report as a correction to repair claims, ours included |
| equivalent | below 1 (and per sample) | Reasoning hurts and the prefix adds nothing |
| interval contains 1 and is not equivalent | | Inconclusive |

**Gate (replaces the one above):** continue for ICML only if PREFIX beats NONE (P1 above) or BACK beats NONE (secondary, Holm p < 0.05 and 97.5% interval above 1). Whether BACK beats *thinking* FRESH is still reported, but no longer enough.

**RANDOM** now cuts at a uniformly chosen proof line **up to the error line** (the old version cut after the error in 42% of Stage 1 attempts, which is hopeless by construction). It tests whether BACK's 3 lines matter, not whether knowing the location matters.

**Difficulty, set now:** a target is *hard* if thinking attempts a0-a7 of Phase A solved it at a rate below 0.25. P1, P2 and BACK/NONE are reported for hard and easier targets, descriptively. EconProver predicts thinking to do relatively better on hard ones.

**New baseline run, E0b and E1b (`prep_nothink.py`, `analyze_nothink.py`):** no-thinking fresh attempts on **all 106** Phase A targets, against thinking attempts a8-a15 of the same targets (a0-a7 define difficulty, so it isn't circular), 32 samples per target:
- **nt_fresh:** the prompt, then a prefill of `import Mathlib` and the statement. Same kind of start as NONE, but on every target and not from a failed attempt.
- **nt_prompt:** the prompt with "Do not write any analysis...". No prefill, so it shows whether NONE's result is only the prefill. Lengths and the share that still reasons are reported.

| Check before E1 | Rule |
|---|---|
| E0b: 106 targets x 2 samples of both arms | nt_fresh closes a block and keeps the statement on 90%; Lean system errors at most 5% |
| nt_prompt ignores the instruction in more than half the samples | Reported, and not called "no-thinking" |
| THINK+PREFIX or FEEDBACK hits the context cap in more than 25% of E0 samples | Dropped from E1 (cost), by this rule only; FEEDBACK stays as a baseline if it passes |
| Lean system errors in E0 above 5% | E0 reported as failed on that check; fix before E1 |

**Power.** P1 and P2 use the same numbers as C1 and C2 (97.5%, 50 problems): 0.97 at a true ratio of 1.5, 0.56 at 1.25. The gate needs an effect near 1.5x to be likely to pass.

**Cost.** E1 core arms unchanged. E0b and E1b: 106 x 2 and 106 x 32 samples of two arms, about 12M tokens and 7,000 proofs: about 6 GPU-hours, cap 10. E1 cap 55 to **65**; total cap 271 to **291**.

**Honesty.** The primaries changed after the E0 early look at 84 attempts of development data, and after the literature check. E1 uses different failures (Phase B) and new draws, so this is not selection on E1's outcomes, but the change must be reported. Nothing about E1's data was seen except BACK in R1. Code: synthetic worlds give the right reading in 0.60-1.00 of runs (40 each), with the rest mostly inconclusive; request builders tested on real Phase A inputs; GPU and Lean parts of the new arms not run.

## To decide before freezing

1. Which 32B or third family to add in E3 (default: Goedel-32B, Kimina as fallback).
2. The total cap (default 291 GPU-hours; the grant is shared).
3. Whether the E3 DeepSeek arms run in the other session or here.
