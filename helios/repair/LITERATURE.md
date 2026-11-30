# Literature review: what is a failed proof worth? (2026-11-29)

**Focus question:** after a proof fails, is the model's reasoning an asset or an anchor for the next try?

When a prover resumes before Lean's first error, Lean has accepted the proof lines that are kept, but it never checked the reasoning before them. No paper found here separates the two.

**How this was done.** About 25 web searches and about 20 papers, mostly abstracts and key sections, not cover to cover. "No paper found" means none in those searches. Depth of reading is marked per paper:

- **S**: key sections read in the source text
- **A**: abstract or introduction, plus a keyword search of the text
- **W**: web search summary only; check before citing

Numbers were copied from the papers' text and should be rechecked against the PDFs before they go into a paper.

## Why it matters for our data

Computed offline from the 872 Stage 1 failed attempts (`data/pilot_attempts.jsonl` and `data/ids/`), finding the last ` ```lean4 ` block before the cut by token id:

| Measure | Value |
|---|---|
| Output tokens before the final proof block (includes earlier drafts) | 75% pooled, 80% median |
| Share of BACK's kept output that precedes that block | 90% |
| Final block length in the failed attempt, mean | 2,211 tokens |
| BACK repair length, mean (Stage 1 report) | 1,598 tokens |
| BACK success per sample (Stage 1 report) | 8.4% |
| Success a redrawn block of 2,211 tokens needs to tie BACK per output token | about 11.6% |

So BACK may mostly be reuse of reasoning. No run has tested this yet.

## 1. Keeping a prefix and continuing usually helps

| Paper | Read | Setting | Finding | Overlap with us |
|---|---|---|---|---|
| [DeepSeek-Prover-V1.5](https://arxiv.org/abs/2408.08152) | S | Lean, 7B, fine-tuned to resume | Invented truncate-and-resume at Lean's first error; can resume from earlier nodes. miniF2F at 4x6400 samples: single-pass 58.4%, plain UCT 58.2%, RMaxTS without tactic state 58.4%, full RMaxTS 59.6%. At 16x6400: 60.2%, 61.1%, 61.1%, 62.7% | Very high on mechanism. Budgets are generations, not tokens; 2,048-token cap |
| [It's the Problem, Not the Path](https://arxiv.org/abs/2609.03436) | S | Informal math, two small models | Prefix against restart at matched generated tokens: prefix wins 9 of 9 exactly matched cells; mostly saves compute, not new reach (largest restart reaches the threshold in 11 of 13) | High on method. No verifier location |
| [ProofCoder](https://arxiv.org/abs/2611.14106) | S | Rocq, agent | Replacing local repair with full restart: 120 to 81 and 48 to 24 lemmas; stopping budget of 200k non-cached tokens | Medium. An agent, not frozen resampling |
| [Trellis](https://arxiv.org/abs/2605.15238) | S | C/C++ and TypeScript compiler errors | Rolls back to a boundary chosen by estimated token cost and success probability; matched-token curves | **Takes the "restart-point policy" contribution**, outside Lean |
| [ROCODE](https://arxiv.org/abs/2411.07112) | S | Python code | Rolls back to the error, then to the highest-entropy statement if it recurs; beats full restart at the same token budget | Very high on entropy rollback |
| [TAAR](https://arxiv.org/abs/2601.11940) | S | Informal reasoning | Trained cut predictor; cutting at the reasoning error beats later and random cuts (compute-matched) | Medium to high |
| [Stochastic backtracking](https://arxiv.org/abs/2605.25143) | A | Informal math with PRMs | Reusing a pool of old prefixes uses fewer tokens | Medium |
| [Intermediate-State Reuse](https://arxiv.org/abs/2610.27662) | A | Composite math | Conditions under which reusing partial results is reliable, with cost bounds | Medium, theory |
| [Generative Compilation](https://arxiv.org/abs/2607.13921) | A | Rust (includes ETH authors) | Compiler feedback on partial programs during generation | Low to medium |

### 1b. Thinking against no thinking (added 2026-11-30)

| Paper | Read | Finding | Overlap with us |
|---|---|---|---|
| [NoThinking](https://arxiv.org/abs/2504.09858) | S | R1-Distill models; on miniF2F and ProofNet no-thinking is comparable to thinking with 3.3-3.7x fewer tokens, with a Lean verifier | **Takes "is thinking worth its tokens"** |
| [EconProver](https://aclanthology.org/2026.acl-long.2121.pdf) (ACL 2026) | S | Total generated tokens as the cost; 8 passes without CoT beat one with it (63.1% against 58.6%) on fewer tokens; CoT helps more on Olympiad-level problems; trained CoT switch | **Takes the per-token comparison in Lean provers** |
| [Well Begun, Half Done](https://arxiv.org/abs/2512.15274) | A | Prefixes from incorrect outputs lower accuracy (up to 27.5% on AIME'24); from correct ones they help | "Failed reasoning hurts", informal, at the start of the trace |

Still open in what was searched: separating failed reasoning from a *verified* proof prefix, against a no-thinking baseline, in formal proving.

## 2. Showing the model its failure often hurts

| Paper | Read | Setting | Finding |
|---|---|---|---|
| [Repair, Retry, and the Cost of Hindsight](https://arxiv.org/abs/2610.22698) (NeurIPS 2026 workshop) | S | Lean, frozen Qwen3.6-27B and DeepSeek-Prover-V2-7B | The failed proof in the prompt lowers success and raises copying. No advantage for repair over fresh, also at equal tokens |
| [Try Again, Don't Look Back](https://arxiv.org/abs/2607.26117) | S | Small code models | Fresh resampling is best below 7B and tied at 7B; the proposed cause is anchoring |
| [Does Fault Localization Beat a Fresh Attempt?](https://arxiv.org/abs/2609.00854) | S | Code, 24-32B models, infilling | Localized infilling loses 3:40 to resampling and copies the removed span in 48.9% of attempts. Has a random-location control and token repricing. Keeps the suffix as well as the prefix; thinking was disabled on Qwen3.6 |
| [Is Self-Repair a Silver Bullet?](https://arxiv.org/abs/2306.09896) | W | Code | Gains are modest once repair cost is counted |
| [How Many Tries Does It Take?](https://arxiv.org/abs/2604.10508) | A (token claim W) | Code, 8B and larger | **Opposite for stronger models:** repair uses fewer tokens than resampling |
| [Repair or Resample?](https://arxiv.org/abs/2608.25920) | W | Multi-agent traces | Symptom-driven repair beats unguided rerunning (20.15% against 6.90%, as cited in 2609.00854) |

## 3. Other repair in Lean

| Paper | Read | What it does |
|---|---|---|
| [Fix, Not Just Resample](https://arxiv.org/abs/2610.26942) | S | Repairs single tactics inside search with a separate 4B model, at matched wall-clock |
| [Compile to Compress](https://arxiv.org/abs/2604.18587) (ICML 2026) | S | Trains a refiner. PutnamBench output tokens 925M to 476M, but input tokens 54M to 510M |
| [APOLLO](https://arxiv.org/abs/2505.05758) (NeurIPS 2025) | S | Isolates and re-proves failing sub-lemmas; PutnamBench 11 solved at 579K tokens against 10 at 1.1M |
| [MechMath](https://arxiv.org/abs/2603.24465) (COLM 2026) | A | Isolates failed subgoals with `sorry` |
| [MathEye](https://arxiv.org/abs/2611.22103) | A | Replaces failing fragments with placeholders and asks a mathematician |
| [Compiler-Guided Adaptive Proof Search](https://arxiv.org/abs/2608.18084) | A | Refines the current best proof; restarts on stagnation |
| [Pythagoras-Prover](https://arxiv.org/abs/2606.12594) | A | Argues restarts compete with self-correction once attention cost is counted |
| [APRIL](https://arxiv.org/abs/2602.02990) | W | 260,000 supervised repair examples |

## 4. Allocating compute

| Paper | Read | What it does |
|---|---|---|
| [ETH router](https://arxiv.org/abs/2606.04883) | A | Attempt / Terminate. Lists self-correction as an untested extension |
| [BudgetPV](https://arxiv.org/abs/2611.26906) | A | Allocates across provers and subgoals, including Goedel-8B and 32B |
| [Fractured Sampling](https://arxiv.org/abs/2505.12992) | S | Several solutions per reasoning trace, at several depths. Not conditioned on a verified failure |
| [ReD](https://arxiv.org/abs/2601.21522) | A | Theory and tests of resetting whole attempts |

## The gap

Sections 1 and 2 point in opposite directions, and their setups differ in too many ways to say why. A prover with **unchecked reasoning** and a **verified proof prefix** lets the causes be separated. The 2x2, on the same failures and at equal tokens:

| | Drop the proof prefix | Keep the verified prefix |
|---|---|---|
| **Drop the reasoning** | FRESH | PREFIX-ONLY (new) |
| **Keep the failed reasoning** | BLOCK (new) | BACK / LOCAL |

Controls:

- **Swapped reasoning**, from another failed attempt at the same problem: is this trace special?
- **Random cut** of matched length: does Lean's location matter?
- **FEEDBACK** (failure shown in the prompt): does seeing the error anchor the model?

PREFIX-ONLY changes the prompt format, so first check that the prover handles a partial proof normally.

| Result | What the paper says |
|---|---|
| BACK beats BLOCK and the random cut | Verified progress has value beyond cached thinking (strongest) |
| PREFIX-ONLY beats BACK | The failed reasoning is an anchor (surprising and useful) |
| BLOCK ties BACK | The gain is cached reasoning (weakest; close to Fractured Sampling) |
| Depends on error type or model | Publishable only if it holds on held-out problems |

## What not to claim

- Cut-and-resume as a method (DeepSeek-Prover-V1.5).
- Entropy rollback (ROCODE). Our negative result is about a different decision: which repair to use.
- A restart-point policy (Trellis).
- Reusing one reasoning trace for several solutions (Fractured Sampling).
- "Is thinking worth its tokens in Lean" (NoThinking, EconProver), and "failed reasoning hurts" alone (Well Begun, informal).
- "First matched-token comparison" (2609.03436; in Lean, 2610.22698 for prompt repair).

## Focus, in order

1. The 2x2 and controls on the 793 Phase A failures.
2. Two more reasoning provers.
3. One non-Putnam benchmark.
4. One non-Lean setting (Verus, Dafny): the biggest boost for ICML, and the first to drop if time is short.

Supporting sections: the confirmed 3.04x ([ROUTER_PLAN.md](lemma_pilot/ROUTER_PLAN.md)), the entropy negative result ([DESIGN.md](DESIGN.md)), and the biased cost-AUC test ([PLAN.md](lemma_pilot/PLAN.md), Amendment 2).

Drop: the router, the restart policy, entropy gating as a method, and new-solve claims.

## Venue

ICML 2027, from the [ICML blog](https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/) (icml.cc itself was unreachable, so check the official call): abstract January 14, paper January 22, 2027. Contribution types include Negative Results, and an AI disclosure statement is mandatory. Suggested gate: around January 5, go only if the result holds on at least two models and two benchmarks with prompt tokens charged.
