#!/usr/bin/env bash

set -euo pipefail

FILE=./scripts/train_voc.py
DEVICE_GPU=0
NPROC_PER_NODE=1

# ===== Attr / Experiment control =====
ATTR_JSON="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json"
EXP_PREFIX="VOC_"

PROJECT_DIR=/root/
LOG_DIR=${PROJECT_DIR}/myvoc_logs/train

EXP_DES=""
TIME_TAG=$(date +"%Y%m%d_%H%M%S")
LOG_FILE=${LOG_DIR}/${EXP_DES}_${TIME_TAG}.log

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}" || exit 1

nohup env CUDA_VISIBLE_DEVICES=${DEVICE_GPU} python -m torch.distributed.launch \
  --nproc_per_node=${NPROC_PER_NODE} \
  --master_port=${MASTER_PORT} \
  ${FILE} \
  --log_tag="${EXP_DES}" \
  --attr_json "${ATTR_JSON}" \
  --rp_enable "${RP_ENABLE}" \
  "$@" > "${LOG_FILE}" 2>&1 &

PID=$!
echo "Started training in background"
echo "PID: ${PID}"
echo "Log: ${LOG_FILE}"
echo "EXP_DES: ${EXP_DES}"
echo "ATTR_JSON: ${ATTR_JSON}"