#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET=scannet
GPU=0
DATA_ROOT="${MEMGS_DATA_ROOT:-}"
CHECKPOINT="${MEMGS_CHECKPOINT:-}"
EVAL_INDEX="${MEMGS_EVAL_INDEX:-}"
CLIP_WEIGHTS="${MEMGS_CLIP_WEIGHTS:-}"
OUTPUT_ROOT="${MEMGS_OUTPUT_ROOT:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset) DATASET="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --data-root) DATA_ROOT="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --index) EVAL_INDEX="$2"; shift 2 ;;
        --clip-weights) CLIP_WEIGHTS="$2"; shift 2 ;;
        --output) OUTPUT_ROOT="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash scripts/run_memgs.sh [--dataset scannet|scannetpp] [--gpu 0]"
            echo "  [--data-root PATH] [--checkpoint PATH] [--index PATH]"
            echo "  [--clip-weights PATH] [--output PATH] [Hydra overrides...]"
            exit 0 ;;
        *) break ;;
    esac
done
case "$DATASET" in
    scannet|scannetpp) ;;
    *) echo "Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
cd "$PROJECT_ROOT"
DATA_ROOT="${DATA_ROOT:-$PROJECT_ROOT/dataset/$DATASET}"
CHECKPOINT="${CHECKPOINT:-$PROJECT_ROOT/pretrained/memgs_${DATASET}.ckpt}"
EVAL_INDEX="${EVAL_INDEX:-$DATA_ROOT/evaluation_index.json}"
CLIP_WEIGHTS="${CLIP_WEIGHTS:-$PROJECT_ROOT/pretrained/convnext_large_d_320_laion2b_s29b_b131k_ft_soup.bin}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs_memgs/$DATASET}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$PROJECT_ROOT/src/third_party/MinkowskiEngine:$PROJECT_ROOT/src/third_party:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -m src.main \
    "+experiment@_global_=$DATASET/memgs.yaml" \
    output_dir=memgs mode=test dataset/view_sampler=evaluation \
    "dataset.roots=[$DATA_ROOT]" "checkpointing.load=$CHECKPOINT" \
    "dataset.view_sampler.index_path=$EVAL_INDEX" \
    dataset.view_sampler.num_context_views=103 model.encoder.num_views=30 \
    model.encoder.use_gt_depth=true wandb.mode=disabled \
    "model.encoder.clip_model_path=$CLIP_WEIGHTS" \
    "model.encoder.output_path=$OUTPUT_ROOT" "$@"
