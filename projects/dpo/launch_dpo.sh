#!/bin/bash
#
# DPO smoke run for a MELT checkpoint, inside the TRL 1.20 trial image.
#
#   # print the command, submit nothing
#   DRY_RUN=1 CKPT=/host/path/checkpoint DATASET_DIR=/host/path/dataset \
#       bash projects/dpo/launch_dpo.sh
#
#   CKPT=/host/path/checkpoint DATASET_DIR=/host/path/dataset \
#       bash projects/dpo/launch_dpo.sh
#
# Extra arguments after the launcher are forwarded to train_dpo as config
# overrides. The default image is the unpromoted TRL 1.20 trial image; see
# docs/hpc_runbook.md "Which container image".
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$REPO_ROOT"

SITE="${SITE:-artemis}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-config/accelerate/ddp.yaml}"

: "${CKPT:?set CKPT to the host path of the starting MELT checkpoint directory}"
: "${DATASET_DIR:?set DATASET_DIR to the host path of the HF preference dataset directory}"

# Container-side paths. Bind the checkpoint's parent directory so the same
# command works for any checkpoint directory name.
CKPT_PARENT="$(dirname "$CKPT")"
CKPT_NAME="$(basename "$CKPT")"
CKPT_IN_CONTAINER="/workspace/dpo_ckpt/${CKPT_NAME}"
DATASET_IN_CONTAINER="/workspace/dpo_dataset"

export MELT_TRAIN_MODULE=melt.training.train_dpo
export SINGULARITY_IMG="${SINGULARITY_IMG:-/mnt/scratch-artemis/${USER}/melt-data/melt_cuda126_trl120.sif}"
export MELT_GPUS_PER_NODE="${MELT_GPUS_PER_NODE:-2}"
export MELT_QOS="${MELT_QOS:-gpu-debug}"
export MELT_PARTITION="${MELT_PARTITION:-h100}"
export MELT_TIME="${MELT_TIME:-00:50:00}"
# run_train_singularity.sbatch consumes MELT_EXTRA_BINDS on the host while
# building the bind mounts (before entering the container), so it needs no
# SINGULARITYENV_ forwarding into the job.
export MELT_EXTRA_BINDS="${DATASET_DIR}:${DATASET_IN_CONTAINER},${CKPT_PARENT}:/workspace/dpo_ckpt"

CMD=(
    infra/runners/submit-container.sh "$SITE" "$ACCELERATE_CONFIG"
    --config projects/dpo/dpo.yaml
    --model.ckpt "$CKPT_IN_CONTAINER"
    --dpo.dataset.path "$DATASET_IN_CONTAINER"
    "$@"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "[DRY_RUN] MELT_TRAIN_MODULE=${MELT_TRAIN_MODULE} SINGULARITY_IMG=${SINGULARITY_IMG} MELT_GPUS_PER_NODE=${MELT_GPUS_PER_NODE} MELT_QOS=${MELT_QOS} MELT_PARTITION=${MELT_PARTITION} MELT_TIME=${MELT_TIME} MELT_EXTRA_BINDS=${MELT_EXTRA_BINDS}"
    printf '[DRY_RUN] would run:'
    printf ' %q' "${CMD[@]}"
    printf '\n'
    exit 0
fi

exec "${CMD[@]}"
