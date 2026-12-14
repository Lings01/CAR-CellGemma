#!/usr/bin/env bash
# CAR-CellGemma v3.1 (102 Human WTA Cohorts, 10.36M Cells) Full Detached RTX A6000 Training & Benchmark Chain
#
# Strict Rule 0:
#   - READ-ONLY on v1 (${CAR_CELLGEMMA_HOME:-./workspace}/{data,corpus,checkpoints,eval}), v2/, and v3/.
#   - Writes ALL v3.1 checkpoints, caches, logs, and evaluations strictly under ${CAR_CELLGEMMA_HOME:-./workspace}/v3_1/.
#
# Usage (detached on GPU host after v3.0 GPU chain finishes and v3_1 CPU Steps 03+04 finish):
#   nohup bash ${CAR_CELLGEMMA_HOME:-./workspace}/v3_1/scripts/training_v3_1/run_v3_1_full_chain.sh \
#     > ${CAR_CELLGEMMA_HOME:-./workspace}/v3_1/logs/v3_1_master_chain.log 2>&1 &
#
# Optional toggles:
#   RUN_SKIP_ANCHORED=0   # Skip secondary P1a-2 skip_anchored ablation (~10h faster; primary pure_neural always runs)
#   DENSE_MAX_STEPS=1000  # Override P1a optimizer steps
#   DENSE_BS=2            # Micro-batch size for P1a (2 with grad_accum=8 -> ~24-26 GiB VRAM; set DENSE_BS=1 DENSE_ACCUM=16 if needed)
#   DENSE_ACCUM=8

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

PY="${CAR_CELLGEMMA_HOME:-./workspace}/.venv/bin/python"
MODEL="${CELLGEMMA_MODEL_PATH:-./models/cellgemma-e4b}"
V2="${CAR_CELLGEMMA_HOME:-./workspace}/v2"
V3="${CAR_CELLGEMMA_HOME:-./workspace}/v3"
V3_1="${V3_1:-${CAR_CELLGEMMA_HOME:-./workspace}/v3_1}"
SCRIPTS="$V3_1/scripts/training_v3_1"
VOCAB="$V3_1/data/processed/gene_vocab.json"
LOGS="$V3_1/logs"
CKPTS="$V3_1/checkpoints"
CACHE="$V3_1/cache"
EVAL="$V3_1/eval/v3_1_benchmark"

RUN_SKIP_ANCHORED="${RUN_SKIP_ANCHORED:-1}"
DENSE_MAX_STEPS="${DENSE_MAX_STEPS:-1000}"
DENSE_BS="${DENSE_BS:-2}"
DENSE_ACCUM="${DENSE_ACCUM:-8}"

# Rule 0 hard path guard
case "$(realpath -m "$V3_1")" in
  "${CAR_CELLGEMMA_HOME:-./workspace}"|"${CAR_CELLGEMMA_HOME:-./workspace}/v2"*|"${CAR_CELLGEMMA_HOME:-./workspace}/v3"|"${CAR_CELLGEMMA_HOME:-./workspace}/v3/"*)
    echo "[ERROR] Rule 0 violation: V3_1=$V3_1 points to protected v1/v2/v3 tree!" >&2
    exit 1
    ;;
esac

mkdir -p "$LOGS" "$CKPTS" "$CACHE" "$EVAL"

echo "================================================================================"
echo "[v3.1-chain] Started $(date -u +%Y-%m-%dT%H:%M:%SZ) | host=$(hostname) | GPU=$CUDA_VISIBLE_DEVICES"
echo "[v3.1-chain] V3_1=$V3_1 | RUN_SKIP_ANCHORED=$RUN_SKIP_ANCHORED | DENSE_MAX_STEPS=$DENSE_MAX_STEPS (bs=$DENSE_BS accum=$DENSE_ACCUM)"
echo "================================================================================"

# Pre-flight verification: corpus Step 03 (10/10 zero-leakage) & MIL Step 04 ready
if [[ ! -f "$V3_1/corpus/sft/sft_stats_v3.json" ]]; then
  echo "[ERROR] Missing $V3_1/corpus/sft/sft_stats_v3.json — wait for 03_build_v3_1_corpus_and_vectors.py!" >&2
  exit 1
fi
if [[ ! -f "$V3_1/corpus/mil_v3/mil_v3_manifest.json" ]]; then
  echo "[ERROR] Missing $V3_1/corpus/mil_v3/mil_v3_manifest.json — wait for 04_build_v3_1_mil_survival.py!" >&2
  exit 1
fi
if [[ ! -f "$VOCAB" ]]; then
  echo "[ERROR] Missing $VOCAB" >&2
  exit 1
fi

"$PY" -c "
import json
st = json.load(open('$V3_1/corpus/sft/sft_stats_v3.json'))
a10 = st.get('zero_leakage_assertions_10', {})
assert st.get('schema_version') == '3.1.0', f'Unexpected schema: {st.get(\"schema_version\")}'
assert all(bool(v.get('passed', v) if isinstance(v, dict) else v) for v in a10.values()), f'Failed assertions: {a10}'
print(f'[v3.1-preflight] PASS | cohorts={st.get(\"n_wta_cohorts_scanned\")} | sft={st.get(\"sft_counts\")}')
"

# Stage read-only copy of verified Base-CellGemma self-distilled replay into v3_1/cache/
REPLAY_CACHE="$CACHE/self_distilled_replay_from_v2.jsonl"
if [[ ! -f "$REPLAY_CACHE" ]]; then
  if [[ -f "$V2/checkpoints/stage_b_lora_sft_v2/self_distilled_replay.jsonl" ]]; then
    cp -p "$V2/checkpoints/stage_b_lora_sft_v2/self_distilled_replay.jsonl" "$REPLAY_CACHE"
    echo "[v3.1-preflight] Copied read-only Base-CellGemma replay cache -> $REPLAY_CACHE"
  elif [[ -f "$V3/checkpoints/p3a_polarity_sft_v3/self_distilled_replay.jsonl" ]]; then
    cp -p "$V3/checkpoints/p3a_polarity_sft_v3/self_distilled_replay.jsonl" "$REPLAY_CACHE"
    echo "[v3.1-preflight] Copied read-only Base-CellGemma replay cache -> $REPLAY_CACHE"
  else
    echo "[v3.1-preflight] No existing replay cache found; P3a will distill fresh from Base CellGemma."
  fi
fi

run_stage() {
  local stage_name="$1"
  shift
  local marker="$LOGS/.done_${stage_name}"
  if [[ -f "$marker" ]]; then
    echo "[v3.1-chain] SKIP $stage_name (marker exists: $marker)"
    return 0
  fi
  echo "[v3.1-chain] >>> START $stage_name ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
  local t_start
  t_start=$(date +%s)
  "$@" > "$LOGS/${stage_name}.log" 2>&1
  local t_end
  t_end=$(date +%s)
  touch "$marker"
  echo "[v3.1-chain] <<< DONE  $stage_name ($((t_end - t_start))s)"
}

# 1. Stage A1: Train Fresh 102-Cohort ExpressionDecoder MLPs (~10-15 min, <1.5 GiB VRAM)
run_stage "00_stage_a1_decoders_v3_1" \
  "$PY" -u "$SCRIPTS/00_train_stage_a1_decoders_v3_1.py" \
    --project-root "$V3_1" \
    --gene-vocab-json "$VOCAB" \
    --train-all-domains \
    --init-from-cellgemma-decoders "$MODEL/decoders" \
    --output-dir "$CKPTS/stage_a1_decoders_v3_1"

DEC_V3_1="$CKPTS/stage_a1_decoders_v3_1/decoders"

# 2. P1a-1 (PRIMARY): v3.1-Dense pure_neural from pristine base CellGemma (0% cross-version bleed!)
run_stage "01_p1a_dense_pure_v3_1" \
  "$PY" -u "$SCRIPTS/01_train_v3_1_dense_dual_head.py" \
    --project-root "$V3_1" \
    --gene-vocab-json "$VOCAB" \
    --model-path "$MODEL" \
    --arch-mode pure_neural \
    --use-v3-context \
    --micro-batch-size "$DENSE_BS" \
    --grad-accum-steps "$DENSE_ACCUM" \
    --max-prompt-tokens 2560 \
    --max-steps "$DENSE_MAX_STEPS" \
    --freeze-backbone-steps 50 \
    --eval-every-steps 100 \
    --val-eval-max 1500 \
    --output-dir "$CKPTS/p1a_dense_pure_v3_1"

# 3. P1a-2 (OPTIONAL ABLATION): v3.1-Dense skip_anchored (grouped 5-fold OOF RidgeSkip)
if [[ "$RUN_SKIP_ANCHORED" == "1" ]]; then
  run_stage "01_p1a_dense_skip_v3_1" \
    "$PY" -u "$SCRIPTS/01_train_v3_1_dense_dual_head.py" \
      --project-root "$V3_1" \
      --gene-vocab-json "$VOCAB" \
      --model-path "$MODEL" \
      --arch-mode skip_anchored \
      --use-v3-context \
      --micro-batch-size "$DENSE_BS" \
      --grad-accum-steps "$DENSE_ACCUM" \
      --max-prompt-tokens 2560 \
      --max-steps "$DENSE_MAX_STEPS" \
      --freeze-backbone-steps 50 \
      --eval-every-steps 100 \
      --val-eval-max 1500 \
      --output-dir "$CKPTS/p1a_dense_skip_v3_1"
fi

# 4. P3a: 5-Bucket Polarity-Balanced Discrete LoRA-SFT (800 steps, 12% Base-CellGemma replay)
run_stage "03_p3a_polarity_sft_v3_1" \
  "$PY" -u "$SCRIPTS/03_train_v3_1_polarity_sft.py" \
    --project-root "$V3_1" \
    --gene-vocab-json "$VOCAB" \
    --decoders-dir "$DEC_V3_1" \
    --model-path "$MODEL" \
    --use-v3-context \
    --replay-cache "$REPLAY_CACHE" \
    --reuse-replay-cache \
    --target-replay-ratio 0.12 \
    --max-steps 800 \
    --eval-every 100 \
    --eval-gen-samples 40 \
    --output-dir "$CKPTS/p3a_polarity_sft_v3_1"

# 5. P1b: Strictly Val-Only Monotonic Rank-Decayed Shrinkage Calibration on Stage-B v3.1
run_stage "01b_p1b_shrinkage_v3_1" \
  "$PY" -u "$SCRIPTS/01b_calibrate_discrete_shrinkage_v3_1.py" \
    --project-root "$V3_1" \
    --gene-vocab-json "$VOCAB" \
    --decoders-dir "$DEC_V3_1" \
    --model-path "$MODEL" \
    --adapter-dir "$CKPTS/p3a_polarity_sft_v3_1/best_val_composite" \
    --use-v3-context \
    --max-val-per-domain 64 \
    --gen-batch-size 4 \
    --output-json "$CKPTS/p1b_shrinkage_v3_1/shrinkage_calibration.json"

# 6. P3b: Constrained-Aligned Polarity-Contrastive Offline DPO (300 stratified 5-bucket prompts)
run_stage "04_p3b_constrained_dpo_v3_1" \
  "$PY" -u "$SCRIPTS/04_train_v3_1_constrained_dpo.py" \
    --project-root "$V3_1" \
    --gene-vocab-json "$VOCAB" \
    --decoders-dir "$DEC_V3_1" \
    --shrinkage-json "$CKPTS/p1b_shrinkage_v3_1/shrinkage_calibration.json" \
    --model-path "$MODEL" \
    --sft-adapter-dir "$CKPTS/p3a_polarity_sft_v3_1/best_val_composite" \
    --use-v3-context \
    --rollout-mode mixed \
    --num-rollouts 4 \
    --max-prompts 300 \
    --dpo-epochs 2 \
    --grad-accum-steps 8 \
    --eval-val-prompts 40 \
    --output-dir "$CKPTS/p3b_constrained_dpo_v3_1"

# 7. P2: 102-Cohort 3-Stream Clinical Outcome, Disease-Stratified Survival & Immortal-Time-Guarded Landmark LOCO
# Uses v3.1 pure_neural Dense for Stream-2 Δ_virtual and v3.1 Stage-C DPO for Stream-3 embeddings (0% blind LOCO exposure!)
run_stage "02_p2_tristream_survival_v3_1" \
  "$PY" -u "$SCRIPTS/02_train_v3_1_tristream_survival.py" \
    --model-path "$MODEL" \
    --corpus-dir "$V3_1/corpus" \
    --gene-vocab "$VOCAB" \
    --dense-ckpt-dir "$CKPTS/p1a_dense_pure_v3_1/best_val_composite" \
    --stream3-lora-adapter "$CKPTS/p3b_constrained_dpo_v3_1/best_val_reward" \
    --output-dir "$CKPTS/p2_tristream_survival_v3_1"

# 8. Stage 05: Unified 4-Axis & 12->49->102 Scaling-Law Benchmark (v2/v3.0 refs strictly on mutually-blind v2_matched_loco!)
EVAL_ARGS=(
  --project-root "$V3_1"
  --model-path "$MODEL"
  --gene-vocab-json "$VOCAB"
  --base-decoder-dir "$MODEL/decoders"
  --car-decoders-dir "$DEC_V3_1"
  --shrinkage-json "$CKPTS/p1b_shrinkage_v3_1/shrinkage_calibration.json"
  --v3-stage-b-adapter "$CKPTS/p3a_polarity_sft_v3_1/best_val_composite"
  --v3-stage-c-adapter "$CKPTS/p3b_constrained_dpo_v3_1/best_val_reward"
  --dense-pure-ckpt "$CKPTS/p1a_dense_pure_v3_1/best_val_composite"
  --tristream-dir "$CKPTS/p2_tristream_survival_v3_1"
  --use-v3-context
  --max-examples-per-axis 96
  --min-v2-matched-quota 48
  --gen-batch-size 4
  --output-dir "$EVAL"
)

[[ -d "$CKPTS/p1a_dense_skip_v3_1/best_val_composite" ]] && EVAL_ARGS+=(--dense-skip-ckpt "$CKPTS/p1a_dense_skip_v3_1/best_val_composite")
[[ -d "$V2/checkpoints/stage_b_lora_sft_v2/best_val_composite" ]] && EVAL_ARGS+=(--v2-stage-b-adapter "$V2/checkpoints/stage_b_lora_sft_v2/best_val_composite")
[[ -d "$V2/checkpoints/stage_c_dpo_v2/best_val_reward" ]] && EVAL_ARGS+=(--v2-stage-c-adapter "$V2/checkpoints/stage_c_dpo_v2/best_val_reward")
[[ -d "$V3/checkpoints/p1a_dense_pure_v3/best_val_composite" ]] && EVAL_ARGS+=(--v3-0-dense-pure-ckpt "$V3/checkpoints/p1a_dense_pure_v3/best_val_composite")
[[ -d "$V3/checkpoints/p1a_dense_skip_v3/best_val_composite" ]] && EVAL_ARGS+=(--v3-0-dense-skip-ckpt "$V3/checkpoints/p1a_dense_skip_v3/best_val_composite")

run_stage "05_eval_v3_1_benchmark" \
  "$PY" -u "$SCRIPTS/05_eval_car_cellgemma_v3_1_benchmark.py" "${EVAL_ARGS[@]}"

echo "================================================================================"
echo "[v3.1-chain] ALL STAGES COMPLETE ($(date -u +%Y-%m-%dT%H:%M:%SZ)) -> $EVAL"
echo "================================================================================"
