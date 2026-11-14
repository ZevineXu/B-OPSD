#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

BASE_MODEL="${BASE_MODEL:-/work/xuzhi/models/Qwen3-1.7B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./output_my/qwen31b_problem_brief_opsd_my_v3_base_model_brief_selfthink_refresh}"
RUN_CONFIG="${RUN_CONFIG:-qwen31b_problem_brief_opsd_my_v3_base_model_brief_refresh}"
BRIEF_CACHE="${BRIEF_CACHE:-/work/xuzhi/code/B-OPSD/contract_cache/problem_briefs_my_v2_selfthink_1b_base_model_refresh_reverse.jsonl}"
PROBLEM_BRIEF_SOURCE="${PROBLEM_BRIEF_SOURCE:-base_model}"
export PROBLEM_BRIEF_ALLOW_SOURCE_MODEL_MISMATCH=0

MAX_STEPS="${MAX_STEPS:-100}"
SAVE_STEPS="${SAVE_STEPS:-25}"
SKIP_TRAINING="${SKIP_TRAINING:-0}"
# 0 means that checkpoint sweeps repeat until the script is interrupted.
EVAL_SWEEPS="${EVAL_SWEEPS:-0}"
EVAL_START_CHECKPOINT="${EVAL_START_CHECKPOINT:-25}"
AIME_GPU="${AIME_GPU:-0}"
HMMT_GPU="${HMMT_GPU:-1}"

TRAIN_OUTPUT_DIR="$OUTPUT_ROOT"
if [[ "$TRAIN_OUTPUT_DIR" != *"$RUN_CONFIG" ]]; then
    TRAIN_OUTPUT_DIR="$TRAIN_OUTPUT_DIR/$RUN_CONFIG"
fi

LOG_DIR="${LOG_DIR:-$OUTPUT_ROOT/pipeline_logs}"
EVAL_RUN_ID="${EVAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-$TRAIN_OUTPUT_DIR/repeated_eval/$EVAL_RUN_ID}"

OPSD_ENV_BIN="${OPSD_ENV_BIN:-/work/xuzhi/miniconda3/envs/opsd/bin}"
PYTHON_BIN="${PYTHON_BIN:-$OPSD_ENV_BIN/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-$OPSD_ENV_BIN/accelerate}"
VAL_N="${VAL_N:-12}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-0.95}"

log() {
    printf '[%(%F %T)T] %s\n' -1 "$*"
}

die() {
    log "ERROR: $*" >&2
    exit 1
}

[[ "$PROBLEM_BRIEF_SOURCE" == "base_model" ]] || die "PROBLEM_BRIEF_SOURCE must be base_model when checkpoint brief refresh is enabled."
[[ "$SKIP_TRAINING" =~ ^[01]$ ]] || die "SKIP_TRAINING must be 0 or 1."
[[ "$EVAL_SWEEPS" =~ ^(0|[1-9][0-9]*)$ ]] || die "EVAL_SWEEPS must be a nonnegative integer (0 means forever)."
[[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || die "MAX_STEPS must be a positive integer."
[[ "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]] || die "SAVE_STEPS must be a positive integer."
[[ "$EVAL_START_CHECKPOINT" =~ ^[1-9][0-9]*$ ]] || die "EVAL_START_CHECKPOINT must be a positive integer."
[[ "$VAL_N" =~ ^[1-9][0-9]*$ ]] || die "VAL_N must be a positive integer."
[[ "$MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer."
[[ "$AIME_GPU" != "$HMMT_GPU" ]] || die "AIME_GPU and HMMT_GPU must be different."
(( MAX_STEPS % SAVE_STEPS == 0 )) || die "MAX_STEPS must be divisible by SAVE_STEPS so every expected checkpoint is saved."
[[ -d "$BASE_MODEL" ]] || die "Base model directory not found: $BASE_MODEL"
[[ -x "$PYTHON_BIN" ]] || die "Python executable not found: $PYTHON_BIN"
[[ -x "$ACCELERATE_BIN" ]] || die "Accelerate executable not found: $ACCELERATE_BIN"

CHECKPOINT_STEPS=()
for ((step=SAVE_STEPS; step<=MAX_STEPS; step+=SAVE_STEPS)); do
    if (( step >= EVAL_START_CHECKPOINT )); then
        CHECKPOINT_STEPS+=("$step")
    fi
done
(( ${#CHECKPOINT_STEPS[@]} > 0 )) || die "EVAL_START_CHECKPOINT does not select any checkpoint."

mkdir -p "$LOG_DIR" "$(dirname "$BRIEF_CACHE")"

if [[ "$SKIP_TRAINING" == 1 ]]; then
    log "Skipping training; using checkpoints under $TRAIN_OUTPUT_DIR."
else
    log "Starting B-OPSD training on GPUs $CUDA_VISIBLE_DEVICES."
    "$ACCELERATE_BIN" launch \
        --config_file accelerate.yaml \
        --num_processes 2 \
        --gradient_accumulation_steps 4 \
        --main_process_port "${MAIN_PROCESS_PORT:-12361}" \
        b_opsd_train.py \
        --model_name_or_path "$BASE_MODEL" \
        --learning_rate 5e-6 \
        --max_grad_norm 0.1 \
        --per_device_train_batch_size 4 \
        --gradient_checkpointing \
        --gradient_accumulation_steps 4 \
        --output_dir "$OUTPUT_ROOT" \
        --run_config "$RUN_CONFIG" \
        --max_steps "$MAX_STEPS" \
        --max_completion_length 1024 \
        --save_steps "$SAVE_STEPS" \
        --logging_steps 2 \
        --attn_implementation flash_attention_2 \
        --torch_dtype bfloat16 \
        --max_length 20000 \
        --beta 0 \
        --use_vllm \
        --vllm_mode colocate \
        --vllm_gpu_memory_utilization 0.6 \
        --vllm_tensor_parallel_size 1 \
        --use_peft \
        --lora_r 64 \
        --lora_alpha 128 \
        --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
        --temperature 1.1 \
        --top_p 0.95 \
        --top_k 20 \
        --lmbda 1 \
        --fixed_teacher \
        --jsd_token_clip 0.05 \
        --use_problem_brief \
        --problem_brief_source "$PROBLEM_BRIEF_SOURCE" \
        --problem_brief_cache_path "$BRIEF_CACHE" \
        --problem_brief_batch_size "${PROBLEM_BRIEF_BATCH_SIZE:-64}" \
        --problem_brief_max_tokens "${PROBLEM_BRIEF_MAX_TOKENS:-30720}" \
        --problem_brief_temperature 0.0 \
        --problem_brief_top_p 1.0 \
        --report_to none \
        >"$LOG_DIR/${RUN_CONFIG}_train.log" 2>&1
    log "Training completed. Log: $LOG_DIR/${RUN_CONFIG}_train.log"
fi

# Fail before allocating vLLM if training did not produce usable LoRA checkpoints.
for checkpoint_step in "${CHECKPOINT_STEPS[@]}"; do
    checkpoint="$TRAIN_OUTPUT_DIR/checkpoint-$checkpoint_step"
    [[ -d "$checkpoint" ]] || die "Checkpoint not found: $checkpoint"
    if [[ ! -f "$checkpoint/adapter_model.safetensors" && ! -f "$checkpoint/adapter_model.bin" ]]; then
        die "LoRA adapter weights not found in checkpoint: $checkpoint"
    fi
    [[ -f "$checkpoint/adapter_config.json" ]] || die "adapter_config.json not found in checkpoint: $checkpoint"
done

log "Starting checkpoint sweeps: ${CHECKPOINT_STEPS[*]}"
log "Evaluation assignment: AIME24 -> GPU $AIME_GPU; HMMT25 -> GPU $HMMT_GPU"

run_eval_worker() {
    local gpu="$1"
    local dataset="$2"
    local sweep checkpoint_step checkpoint prefix_dir prefix seed status
    shift 2

    for ((sweep=1; EVAL_SWEEPS == 0 || sweep<=EVAL_SWEEPS; sweep++)); do
        log "GPU $gpu: starting $dataset sweep $sweep (limit=$EVAL_SWEEPS; 0=forever)."
        for checkpoint_step in "${CHECKPOINT_STEPS[@]}"; do
            checkpoint="$TRAIN_OUTPUT_DIR/checkpoint-$checkpoint_step"
            prefix_dir="$EVAL_OUTPUT_ROOT/${dataset}_gpu${gpu}"
            mkdir -p "$prefix_dir"
            prefix="$prefix_dir/${dataset}_checkpoint-${checkpoint_step}_sweep-${sweep}"
            seed=$(( (sweep - 1) * 1000 + checkpoint_step ))

            log "GPU $gpu: evaluating $dataset checkpoint-$checkpoint_step with seed $seed."
            if NCCL_P2P_DISABLE="$NCCL_P2P_DISABLE" CUDA_VISIBLE_DEVICES="$gpu" \
                "$PYTHON_BIN" eval/evaluate_math.py \
                --base_model "$BASE_MODEL" \
                --val_n "$VAL_N" \
                --max_num_seqs "$MAX_NUM_SEQS" \
                --temperature "$EVAL_TEMPERATURE" \
                --gpu_memory_utilization "$EVAL_GPU_MEMORY_UTILIZATION" \
                "$@" \
                --seed "$seed" \
                --dataset "$dataset" \
                --tensor_parallel_size 1 \
                --checkpoint_dir "$checkpoint" \
                --output_file "$prefix.json" \
                >"$prefix.log" 2>&1; then
                printf '0\n' >"$prefix.exit_code"
                log "GPU $gpu: completed $dataset checkpoint-$checkpoint_step."
            else
                status=$?
                printf '%s\n' "$status" >"$prefix.exit_code"
                log "GPU $gpu: FAILED $dataset checkpoint-$checkpoint_step (exit $status); see $prefix.log" >&2
                return "$status"
            fi
        done
    done
}

worker_pids=()
cleanup_workers() {
    local pid
    for pid in "${worker_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    for pid in "${worker_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap 'cleanup_workers; exit 130' INT
trap 'cleanup_workers; exit 143' TERM

run_eval_worker "$AIME_GPU" aime24 "$@" &
worker_pids+=("$!")
run_eval_worker "$HMMT_GPU" hmmt25 "$@" &
worker_pids+=("$!")

if (( EVAL_SWEEPS == 0 )); then
    # An infinite worker should only return on failure; stop its peer as well.
    if wait -n "${worker_pids[@]}"; then
        log "An evaluation worker stopped unexpectedly." >&2
    fi
    cleanup_workers
    worker_pids=()
    exit 1
fi

failed=0
for pid in "${worker_pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
worker_pids=()
exit "$failed"
