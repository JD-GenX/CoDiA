#!/usr/bin/env bash
set -euo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd -P)
AP=$(cd "${CODIA_SRC:-$HERE/../..}" && pwd -P)
export AP
: "${WEIGHTS_DIR:?Set WEIGHTS_DIR to the directory containing both extracted models}"
: "${EVAL_DATA:?Set EVAL_DATA to the one-row JSON file}"
: "${RUN_DIR:?Set RUN_DIR to a new directory on the data disk}"
case "${1:-}" in ""|--prepare-only) ;; *) echo "usage: bash run.sh [--prepare-only]" >&2; exit 2;; esac
PY=$(command -v "${PYTHON_BIN:-python}")
PY=$("$PY" -c 'import sys;print(sys.executable)')
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
WEIGHTS_DIR=$(cd "$WEIGHTS_DIR" && pwd -P)
RUN_DIR=$("$PY" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve())' "$RUN_DIR")
export LVLM_CKPT="$WEIGHTS_DIR/checkpoint-122000" ZIMAGE_DIR="$WEIGHTS_DIR/z_image_merged_lora_3"
export QWEN_VL_DIR="$RUN_DIR/embedded_qwen25" OUTPUT_DIR="$RUN_DIR/generated"
export CONFIG="$AP/scripts/denoiser/evaluation/eval_zimage_stage2_with_reflection_2.yaml"
opts=(--source "$AP" --weights "$WEIGHTS_DIR" --data "$EVAL_DATA" --run "$RUN_DIR")
if [[ -n "${IMAGE_ROOT:-}" ]]; then opts+=(--images "$IMAGE_ROOT"); fi
if [[ "${1:-}" == --prepare-only ]]; then
    exec "$PY" -B "$HERE/prepare.py" "${opts[@]}"
fi

export CUDA_DEVICE_ORDER=PCI_BUS_ID
: "${GPU_ID:?Set GPU_ID to one assigned GPU index or UUID}"
[[ "$GPU_ID" != *,* ]] || { echo "Choose one GPU" >&2; exit 2; }
status=$(nvidia-smi -i "$GPU_ID" --query-gpu=index,uuid,memory.used,utilization.gpu,memory.free --format=csv,noheader,nounits)
IFS=, read -r index uuid used util free <<< "${status// /}"
if [[ ${CUDA_VISIBLE_DEVICES+x} == x ]]; then
    case ",$CUDA_VISIBLE_DEVICES," in
        *",$index,"*|*",$uuid,"*) ;;
        *) echo "GPU is outside CUDA_VISIBLE_DEVICES" >&2; exit 2;;
    esac
fi
busy=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$busy" && $used -lt 64 && $util -eq 0 && $free -gt 60000 ]] || {
    echo "GPU $index does not meet this launcher's idle-device criteria" >&2; exit 4;
}
export GPU_INDEX="$index" CUDA_VISIBLE_DEVICES="$uuid"
"$PY" -B "$HERE/prepare.py" "${opts[@]}"
export EVAL_DATA="$RUN_DIR/generation_input.json"
export HOME="$RUN_DIR" XDG_CACHE_HOME="$RUN_DIR/cache" TMPDIR="$RUN_DIR/tmp"
export HF_HOME="$RUN_DIR/cache/hf" TRITON_CACHE_DIR="$RUN_DIR/triton" TORCH_HOME="$RUN_DIR/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$RUN_DIR/inductor" WANDB_DIR="$RUN_DIR" WANDB_MODE=disabled MPLBACKEND=Agg
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
if [[ -n "${COMPAT_LIBS:-}" ]]; then COMPAT_LIBS=$(cd "$COMPAT_LIBS" && pwd -P); fi
export PYTHONPATH="${COMPAT_LIBS:+$COMPAT_LIBS:}$AP"
cd "$AP"
"$PY" -B -s "$HERE/check_env.py" --source "$AP" --report "$RUN_DIR/environment.json"
"$(dirname "$PY")/accelerate" launch --config_file "$HERE/accelerate.yaml" \
    --num_processes 1 --no_python "$PY" -B -s -u "$HERE/run_codia.py" 2>&1 | tee "$RUN_DIR/generation.log"
test -s "$OUTPUT_DIR/predicted_images/0000.png"
"$PY" -B -c 'import json, sys; x=json.load(open(sys.argv[1])); sys.exit(0 if x.get("complete") is True else 1)' "$RUN_DIR/audit.json"
echo "Saved $OUTPUT_DIR/predicted_images/0000.png"
