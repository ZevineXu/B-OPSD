#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

BASE_MODEL="${BASE_MODEL:-/work/xuzhi/models/Qwen3-1.7B}"
OUTPUT_MY_DIR="${OUTPUT_MY_DIR:-/work/xuzhi/code/B-OPSD/output_my/qwen31b_problem_brief_opsd_my_v3_base_model_brief_selfthink_refresh/qwen31b_problem_brief_opsd_my_v3_base_model_brief_refresh}"
OUTPUT_ALIGNED_DIR="${OUTPUT_ALIGNED_DIR:-/work/xuzhi/code/B-OPSD/output_aligned/qwen31b_opsd_gen1024_fixteacher_temp11_forwardbeta0_clip005}"

OUTPUT_MY_GPU="${OUTPUT_MY_GPU:-0}"
OUTPUT_ALIGNED_GPU="${OUTPUT_ALIGNED_GPU:-1}"

# 0 means repeat forever. Set EVAL_SWEEPS to a positive integer for a bounded run.
EVAL_SWEEPS="${EVAL_SWEEPS:-0}"
VAL_N="${VAL_N:-12}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-30720}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
EVAL_TEMPERATURE="${EVAL_TEMPERATURE:-1.0}"
EVAL_GPU_MEMORY_UTILIZATION="${EVAL_GPU_MEMORY_UTILIZATION:-0.95}"

# A failed evaluation is retried, then recorded and skipped without stopping either GPU.
EVAL_MAX_ATTEMPTS="${EVAL_MAX_ATTEMPTS:-3}"
RETRY_DELAY_SECONDS="${RETRY_DELAY_SECONDS:-15}"

OPSD_ENV_BIN="${OPSD_ENV_BIN:-/work/xuzhi/miniconda3/envs/opsd/bin}"
PYTHON_BIN="${PYTHON_BIN:-$OPSD_ENV_BIN/python}"
EVALUATOR="${EVALUATOR:-eval/evaluate_math.py}"

EVAL_RUN_ID="${EVAL_RUN_ID:-$(date +%Y%m%d_%H%M%S)_$$}"
EVAL_OUTPUT_ROOT="${EVAL_OUTPUT_ROOT:-/work/xuzhi/code/B-OPSD/eval/nonthink_results/$EVAL_RUN_ID}"

CHECKPOINT_STEPS=(25 50 75 100)
DATASETS=(aime24 hmmt25 aime25)

log() {
    printf '[%(%F %T)T] %s\n' -1 "$*"
}

die() {
    log "ERROR: $*" >&2
    exit 1
}

is_positive_integer() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

[[ "$EVAL_SWEEPS" =~ ^(0|[1-9][0-9]*)$ ]] \
    || die "EVAL_SWEEPS must be a nonnegative integer (0 means forever)."
is_positive_integer "$VAL_N" || die "VAL_N must be a positive integer."
is_positive_integer "$MAX_NUM_SEQS" || die "MAX_NUM_SEQS must be a positive integer."
is_positive_integer "$MAX_NEW_TOKENS" || die "MAX_NEW_TOKENS must be a positive integer."
is_positive_integer "$MAX_MODEL_LEN" || die "MAX_MODEL_LEN must be a positive integer."
is_positive_integer "$EVAL_MAX_ATTEMPTS" || die "EVAL_MAX_ATTEMPTS must be a positive integer."
[[ "$RETRY_DELAY_SECONDS" =~ ^[0-9]+$ ]] || die "RETRY_DELAY_SECONDS must be a nonnegative integer."
[[ "$OUTPUT_MY_GPU" =~ ^[0-9]+$ ]] || die "OUTPUT_MY_GPU must be one GPU index."
[[ "$OUTPUT_ALIGNED_GPU" =~ ^[0-9]+$ ]] || die "OUTPUT_ALIGNED_GPU must be one GPU index."
[[ "$OUTPUT_MY_GPU" != "$OUTPUT_ALIGNED_GPU" ]] || die "The two model workers must use different GPUs."
(( MAX_NEW_TOKENS < MAX_MODEL_LEN )) || die "MAX_NEW_TOKENS must be smaller than MAX_MODEL_LEN."
[[ -d "$BASE_MODEL" ]] || die "Base model directory not found: $BASE_MODEL"
[[ -x "$PYTHON_BIN" ]] || die "Python executable not found: $PYTHON_BIN"
[[ -f "$EVALUATOR" ]] || die "Evaluation program not found: $EVALUATOR"

validate_checkpoints() {
    local model_dir="$1"
    local model_name="$2"
    local step checkpoint

    [[ -d "$model_dir" ]] || die "$model_name model directory not found: $model_dir"
    for step in "${CHECKPOINT_STEPS[@]}"; do
        checkpoint="$model_dir/checkpoint-$step"
        [[ -d "$checkpoint" ]] || die "$model_name checkpoint not found: $checkpoint"
        [[ -f "$checkpoint/adapter_config.json" ]] \
            || die "$model_name adapter_config.json not found: $checkpoint"
        if [[ ! -f "$checkpoint/adapter_model.safetensors" && ! -f "$checkpoint/adapter_model.bin" ]]; then
            die "$model_name LoRA adapter weights not found: $checkpoint"
        fi
    done
}

validate_checkpoints "$OUTPUT_MY_DIR" "output_my"
validate_checkpoints "$OUTPUT_ALIGNED_DIR" "output_aligned"
mkdir -p "$EVAL_OUTPUT_ROOT"

run_one_eval() {
    local gpu="$1"
    local model_name="$2"
    local model_dir="$3"
    local dataset="$4"
    local checkpoint_step="$5"
    local sweep="$6"
    shift 6

    local checkpoint="$model_dir/checkpoint-$checkpoint_step"
    local result_dir="$EVAL_OUTPUT_ROOT/$model_name/$dataset"
    local prefix="$result_dir/${dataset}_checkpoint-${checkpoint_step}_sweep-${sweep}"
    # Use the same sampling seed for both models so their results are comparable.
    local seed=$((sweep * 100000 + checkpoint_step * 100))
    local attempt status=1

    mkdir -p "$result_dir"

    for ((attempt=1; attempt<=EVAL_MAX_ATTEMPTS; attempt++)); do
        log "GPU $gpu [$model_name]: $dataset checkpoint-$checkpoint_step, sweep $sweep, attempt $attempt/$EVAL_MAX_ATTEMPTS."

        if NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES="$gpu" \
            "$PYTHON_BIN" "$EVALUATOR" \
                "$@" \
                --base_model "$BASE_MODEL" \
                --checkpoint_dir "$checkpoint" \
                --dataset "$dataset" \
                --val_n "$VAL_N" \
                --temperature "$EVAL_TEMPERATURE" \
                --max_new_tokens "$MAX_NEW_TOKENS" \
                --max_model_len "$MAX_MODEL_LEN" \
                --max_num_seqs "$MAX_NUM_SEQS" \
                --gpu_memory_utilization "$EVAL_GPU_MEMORY_UTILIZATION" \
                --tensor_parallel_size 1 \
                --seed "$seed" \
                --no_thinking \
                --output_file "$prefix.json" \
                >"$prefix.attempt-${attempt}.log" 2>&1; then
            printf '0\n' >"$prefix.exit_code"
            printf '%s\n' "$attempt" >"$prefix.success_attempt"
            log "GPU $gpu [$model_name]: completed $dataset checkpoint-$checkpoint_step, sweep $sweep."
            return 0
        else
            status=$?
            printf '%s\n' "$status" >"$prefix.exit_code"
            log "GPU $gpu [$model_name]: failed $dataset checkpoint-$checkpoint_step (exit $status); log: $prefix.attempt-${attempt}.log" >&2
        fi

        if (( attempt < EVAL_MAX_ATTEMPTS && RETRY_DELAY_SECONDS > 0 )); then
            sleep "$RETRY_DELAY_SECONDS"
        fi
    done

    return "$status"
}

run_model_worker() {
    local gpu="$1"
    local model_name="$2"
    local model_dir="$3"
    shift 3

    local sweep checkpoint_step dataset
    local failures=0

    for ((sweep=1; EVAL_SWEEPS == 0 || sweep<=EVAL_SWEEPS; sweep++)); do
        log "GPU $gpu [$model_name]: starting sweep $sweep (limit=$EVAL_SWEEPS; 0=forever)."

        for checkpoint_step in "${CHECKPOINT_STEPS[@]}"; do
            for dataset in "${DATASETS[@]}"; do
                if ! run_one_eval \
                    "$gpu" "$model_name" "$model_dir" "$dataset" "$checkpoint_step" "$sweep" "$@"; then
                    failures=$((failures + 1))
                fi
            done
        done

        log "GPU $gpu [$model_name]: finished sweep $sweep; cumulative failed items: $failures."
    done

    (( failures == 0 ))
}

worker_pids=()
cleanup_workers() {
    local pid child_pid
    trap - INT TERM
    for pid in "${worker_pids[@]}"; do
        while read -r child_pid; do
            [[ -n "$child_pid" ]] && kill -TERM "$child_pid" 2>/dev/null || true
        done < <(pgrep -P "$pid" 2>/dev/null || true)
        kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "${worker_pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}

trap 'log "Stopping evaluation workers."; cleanup_workers; exit 130' INT
trap 'log "Stopping evaluation workers."; cleanup_workers; exit 143' TERM

log "Non-thinking evaluation output: $EVAL_OUTPUT_ROOT"
log "GPU $OUTPUT_MY_GPU: output_my checkpoints ${CHECKPOINT_STEPS[*]} on ${DATASETS[*]}"
log "GPU $OUTPUT_ALIGNED_GPU: output_aligned checkpoints ${CHECKPOINT_STEPS[*]} on ${DATASETS[*]}"

run_model_worker "$OUTPUT_MY_GPU" "output_my" "$OUTPUT_MY_DIR" "$@" &
worker_pids+=("$!")
run_model_worker "$OUTPUT_ALIGNED_GPU" "output_aligned" "$OUTPUT_ALIGNED_DIR" "$@" &
worker_pids+=("$!")

failed=0
for pid in "${worker_pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
worker_pids=()

if (( failed != 0 )); then
    log "All requested sweeps finished, but one or more evaluations failed after retries." >&2
fi
exit "$failed"
