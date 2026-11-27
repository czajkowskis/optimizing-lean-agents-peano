# Instructions for an AI coding agent: repair pilot, Stage 2

You are helping a researcher (the **operator**, who started you) run Stage 2 of the repair pilot on their Slurm cluster for Szymon Czajkowski. Stage 1 ran earlier on the same cluster, from the same clone, following `helios/repair/AGENT.md`. This page covers only what is different. **The rules, cluster checks, watching and failure table of `helios/repair/AGENT.md` apply unchanged**: read its "Rules", "Step 6" and "Step 7" first.

## Goal

The model Goedel-Prover-V2-8B is asked to repair failed proofs of the hardest problems by resampling from the line where Lean reports the error. The chain also measures what such a repair costs on the GPU. Everything is automated by **one command**:

```bash
bash helios/repair/run.sh --stage2 $OPTS
```

| Job | What it does | Cost |
|---|---|---|
| `repair-s2-originals` (4 CPU jobs) | Recompiles the 16,640 original proofs that came with the clone | up to 12 h each, 32 cores |
| `repair-s2-choose` | **Automatic gate:** checks the recompiled proofs against Stage 1, then picks the attempts to repair | minutes |
| `repair-s2-gen` (4 GPU jobs) | 4 repairs per picked attempt | 2–4 A100-hours in total |
| `repair-s2-bench` (1 GPU job) | Measures prefill versus generation speed | minutes |
| `repair-s2-compile` | Checks every repair with Lean | a few CPU-hours |
| `repair-s2-analyze` | Report and decision, packed into archives | minutes |

**Done means:** `amu_work/repair_stage2/report_stage2.txt` ends with a `DECISION:` line, and `stage2_results.tar.gz` and `stage2_originals.tar.gz` exist in the clone's root folder. Or the chain stopped on a failure you have reported.

## Additional rules

1. Rule 1 of `helios/repair/AGENT.md` also covers `helios/repair/stage2/` and `amu_data/`: don't change them.
2. **Ask the operator before** using more than **8 GPU-hours** for Stage 2, including reruns.
3. Don't delete `amu_work/repair/` (Stage 1's results) or `amu_work/repair_stage2/`.

## Step 1: update the clone and start

```bash
cd <the Stage-1 clone>
git status --short          # expect nothing, or only amu_work/ and *_results.tar.gz
git fetch origin && git checkout amu-rescore && git pull --ff-only
ls helios/repair/stage2/    # originals.py choose.py bench.py analyze.py AGENT.md
```

If `git status` shows changes to tracked files, don't discard them: ask the operator. Use the same `OPTS` as Stage 1 (partition, gres, account, CPU partition). They are in your Stage-1 log or the operator's notes. If you don't have them, redo step 1 of `helios/repair/AGENT.md`.

```bash
bash helios/repair/run.sh --stage2 $OPTS
```

The setup takes minutes, because the venv, model and Lean are reused. Note the printed job ids. If no Lean check passed earlier, a `repair-lean` job runs first; handle it as in step 4 of `helios/repair/AGENT.md`.

## Step 2: the automatic gate

Check `amu_work/logs/repair-s2-choose-*.out` as soon as it finishes.

- **`STAGE2_CHECK_OK` and then `CHOOSE_OK`:** good. Note the line `N Stage-2 problems ..., M never solved; K attempts selected` and the `budget at 4 samples` line. Generation and the benchmark start by themselves.
- **`STAGE2_CHECK_FAILED`:** every later job is cancelled automatically. **Stop.** The recompiled proofs disagree with the original run. Report the whole log. Don't rerun and don't change settings.

If `budget at 4 samples` says over 45M tokens, tell the operator: it may take more than 4 GPU-hours.

## Step 3: watch

Every 30–60 minutes:

```bash
squeue -u $USER
tail -n 2 amu_work/logs/repair-s2-originals-*.out   # [k/n] done
tail -n 2 amu_work/logs/repair-s2-gen-*.out         # [k/n] new tok/s
tail -n 2 amu_work/logs/repair-s2-compile-*.out     # [k/n] compiled
```

## Step 4: failures

**The fix is to run the same `run.sh --stage2 $OPTS` again,** once `squeue` shows no `repair*` jobs. Everything finished is kept: recompiled originals, the selection, samples and compiled repairs.

**Stage-2-specific cases:**
- **An originals job hit its time limit.** Rerun: it continues where it stopped.
- **`repair-s2-bench` failed** (for example a vLLM error about the prefix cache). The analysis runs anyway and charges prompt tokens at 1. Report the bench log's last 30 lines; don't rerun just for the benchmark.

For anything else, use the table in step 7 of `helios/repair/AGENT.md`. Rerun at most 3 times for the same problem.

## Step 5: report

Report once after the gate (`STAGE2_CHECK_OK`, or the failure), and once at the end:

```
Last job finished: <originals / choose / gen / bench / compile / analyze>, or where and why the chain stopped
Archives: <absolute paths and sizes of stage2_results.tar.gz and stage2_originals.tar.gz>
Gate: <the "solved attempts vs Helios ..." and "632 Stage-1 pilot attempts rebuilt ..." lines, and STAGE2_CHECK_OK/FAILED>
Selection: <the "N Stage-2 problems ..." and "budget at 4 samples ..." lines>
Benchmark: <the "prefill ... decode ... alpha = ..." line, or why it failed>
Speed: <typical new tok/s per GPU from the repair-s2-gen logs>
GPU time used for Stage 2: <total, from sacct with grep -E 'JobID|repair-s2-(gen|bench)'>
Reruns needed: <none, or what failed and how it was fixed>
report_stage2.txt: <paste from the "never-solved problems that LOCAL solved" line to the end>
```

If `report_stage2.txt` lists never-solved problems that LOCAL solved, also give the paths in `amu_work/repair_stage2/solved_proofs/`. Don't judge the proofs yourself.
