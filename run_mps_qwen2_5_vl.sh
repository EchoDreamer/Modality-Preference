#!/bin/bash
set -e

# ==============================================================================
# Reproduce Table 1 (MPS / Ours) for Qwen2.5-VL-7B-Instruct on MC^2
# Expected result: S_text = 63.6% (Steering at layer 20, 0-indexed)
# ==============================================================================

export CUDA_VISIBLE_DEVICES=0

MODEL_PATH="/path/to/Qwen2.5-VL-7B-Instruct"
QUESTION_FILE="data/evaluate_final.json"
IMAGE_FOLDER="/path/to/coco2014"
OUT_DIR="outputs/qwen2_5_vl_7b"

HIDDEN_STATES_FILE="${OUT_DIR}/hidden_states_template1.h5"
PROBE_ANSWER_FILE="${OUT_DIR}/probe_template1.jsonl"
STEER_ANSWER_FILE="${OUT_DIR}/steer_layer20_text.jsonl"

# Step 1: Modality Preference Probing (extract hidden states)
python mps_steer_qwen2_5_vl.py \
    --stage probe \
    --model-path "${MODEL_PATH}" \
    --question-file "${QUESTION_FILE}" \
    --image-folder "${IMAGE_FOLDER}" \
    --hidden-states-file "${HIDDEN_STATES_FILE}" \
    --probe-answer-file "${PROBE_ANSWER_FILE}" \
    --text-template template1 \
    --probe-max-new-tokens 16

# Step 2 & 3: Modality Preference Steering at Layer 20 + MC^2 Evaluation
python mps_steer_qwen2_5_vl.py \
    --stage steer \
    --model-path "${MODEL_PATH}" \
    --question-file "${QUESTION_FILE}" \
    --image-folder "${IMAGE_FOLDER}" \
    --hidden-states-file "${HIDDEN_STATES_FILE}" \
    --answer-file "${STEER_ANSWER_FILE}" \
    --steer-layer 20 \
    --steer-direction steer_text \
    --steer-tensor 1 \
    --weight 1.0 \
    --metric-normalize L2 \
    --text-template template1 \
    --number-use-steer 250 \
    --max-new-tokens 16
