#!/bin/bash -l
# E0 (PLAN.md): build the arms on Phase A failures, 150 x all arms x 2 samples, compile, check. GH200 node. Cap 6 GPU-hours.
#   sbatch -A <account> -p <partition> --gres=gpu:1 -t 04:00:00 e0.sh
set -euo pipefail
LP=${LP:-$SCRATCH/lemma-pilot}; OLA=$SCRATCH/ola-putnam20; REPO=${OLA_REPO:-$SCRATCH/optimizing-lean-agents-peano}; W=${W:-24}; VS=$REPO/helios/repair/value_study; D=${D:-$SCRATCH/value-study/e0}
export PATH="$SCRATCH/tools/aarch64:$HOME/.elan/bin:$PATH"; module load CUDA/13.0.2 >/dev/null 2>&1 || true
export CUDA_HOME="${EBROOTCUDA:-${CUDA_HOME:-}}"; PATH=$(printf '%s' "$PATH" | tr ':' '\n' | grep -v '/x86_64/' | paste -sd: -)
export HF_HOME="$SCRATCH/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$REPO" LAKE_PATH="$HOME/.elan/bin/lake" LEAN_WORKSPACE="$OLA/mathlib4"
source "$OLA/.venv/bin/activate"; cd "$REPO"; mkdir -p "$D"   # never `uv run` here: it can recreate the venv
EL=$LP/phase_a2/data/pilot_attempts.jsonl
python "$LP/scripts/validate_b.py" --lp "$LP" --repo "$REPO" --workers $W      # recompiled originals keep their verdicts (exit 3 stops the job)
[ -s "$D/prep.json" ] || python "$VS/prep.py" --elig "$EL" --dirs "$LP"/runs/shard{0,1,2,3,4}/fresh --out "$D" --stage e0 --limit 150
python "$VS/generate_arms.py" --data "$D" --stage e0 --samples 2
python "$VS/compile_arms.py" --data "$D" --workers $W
python "$VS/check_e0.py" --data "$D" --elig "$EL" --samples 2 | tee "$D/report_e0.txt"
