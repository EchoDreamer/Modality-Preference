
<div align="center">

# Evaluating and Steering Modality Preferences in Multimodal Large Language Model



</div>

## Project Overview
Multimodal large language models (MLLMs) have achieved remarkable performance on complex tasks with multimodal context. However, it is still understudied whether they exhibit modality preference when processing multimodal contexts. To study this question, we first build a $MC^2$ benchmark under controlled evidence conflict scenarios to systematically evaluate modality preference, which is the tendency to favor one modality over another when making decisions based on multimodal conflicting evidence. Our extensive evaluation reveals that all 18 tested MLLMs generally demonstrate clear modality bias, and modality preference can be influenced by external interventions. An in-depth analysis reveals that the preference direction can be captured within the latent representations of MLLMs. Built on this, we propose a probing and steering method based on representation engineering to explicitly control modality preference without additional fine-tuning or carefully crafted prompts. Our method effectively amplifies modality preference toward a desired direction and applies to downstream tasks such as hallucination mitigation and multimodal machine translation, yielding promising improvements.


## Install 🛠️
Download and install the specific Transformers from our Repository [**🤗Huggingface**](https://huggingface.co/271754echo/MC2)
```bash
unzip transformers-main.zip
pip install -r requirements.list
cd transformers-main
pip install -e . 
```

## Data
We use the COCO2014 dataset in $MC^2$ for evaluating and steering modality preference.

Add a new key named 'icc' in the "context" of evaluat_final.json, and move the original content of 'context' into the 'icc' dictionary.

## Code 
### Setting
**1. model type**: including single, base_text, base_image and icc

single: input both text and vision context but no instruction towards any modality

base_text: only text context as input 

base_image: only vision context as input

icc: input both text and vision context with instruction towards vision or text modality

**2. inference_type**: including single_multi_no_specific and base_multi

single_multi_no_specific: for single in model type

base_multi: for others in model type

### Inference:
```bash
bash qwen_vl_7b.sh 0 icc base_multi
bash qwen_vl_7b.sh 0 single single_multi_no_specific
bash qwen_vl_7b.sh 0 base_text base_multi
bash qwen_vl_7b.sh 0 base_image base_multi
```
Saving hidden_states in results/$version/$mode_type/$inference_type/$model.h5

### PCA analyse
```bash
python pca.py
```
- For pca.py, set the file paths for `file_single` and `file_instruction` as follows:

  - To generate the hidden states for `file_single`, run:
    ```bash
    bash qwen_vl_7b.sh 0 single single_multi_no_specific
    ```
  - To generate the hidden states for `file_instruction`, run:
    ```bash
    bash qwen_vl_7b.sh 0 icc base_multi
    ```


## Modality Preference Steering (MPS) — Table 1 Reproduction (`Qwen2.5-VL-7B-Instruct`)

Standalone implementation of **Modality Preference Probing** and **Modality Preference Steering** from *"Evaluating and Steering Modality Preferences in Multi-modal LLMs"* for reproducing the `Qwen2.5-VL-7B-Instruct` result on **MC²** (Table 1).

### Requirements

- Python >= 3.10
- PyTorch (bfloat16 / CUDA)
- `transformers` (supporting `Qwen2_5_VLForConditionalGeneration`, e.g., `>=4.49.0`)
- `qwen-vl-utils`
- `h5py`, `tqdm`, `Pillow`
- Optional (recommended, used in our experiments): `flash-attn` (`--attn-implementation flash_attention_2`; falls back automatically if unavailable)

> **Note:** Steering is implemented via a standard PyTorch `register_forward_hook` on decoder layer `20` (0-indexed), so **no manual patch to `transformers` is needed**.

### Files

- `mps_steer_qwen2_5_vl.py`: Unified script supporting hidden-state probing (`--stage probe`), steering (`--stage steer`), evaluation (`--stage eval`), or end-to-end execution (`--stage all`).
- `run_mps_qwen2_5_vl.sh`: Ready-to-run shell script with the exact Table 1 configuration for `Qwen2.5-VL-7B-Instruct`.

### Configuration (Table 1, `Qwen2.5-VL-7B-Instruct`, Text↑)

| Parameter | Value |
| :--- | :--- |
| Model | `Qwen2.5-VL-7B-Instruct` |
| Target Layer (`--steer-layer`) | `20` (0-indexed decoder layer) |
| Steering Direction (`--steer-direction`) | `steer_text` |
| Scaling (`--metric-normalize`, `--weight`) | `L2`, `1.0` |
| Prompt Template (`--text-template`) | `template1` |
| Probing Samples per Task (`--number-use-steer`) | `250` (2,000 total across 8 tasks) |
| Precision / Attention | `bfloat16` / `flash_attention_2` |

### Pre-extracted Hidden States (Optional)

To skip Stage 1 (`--stage probe`) and run steering directly, you can download the cached probing hidden states for `Qwen2.5-VL-7B-Instruct` from Hugging Face:
- Repository: `https://huggingface.co/271754echo/MC2`
- File path: `hidden_states/Qwen2.5-VL-7B-Instruct.h5`

Then run `--stage steer` directly with `--hidden-states-file /path/to/Qwen2.5-VL-7B-Instruct.h5`.

### Usage

Edit `MODEL_PATH`, `QUESTION_FILE`, and `IMAGE_FOLDER` in `run_mps_qwen2_5_vl.sh`, then run:

```bash
bash run_mps_qwen2_5_vl.sh
```

Or run end-to-end in one command:

```bash
python mps_steer_qwen2_5_vl.py \
    --stage all \
    --model-path /path/to/Qwen2.5-VL-7B-Instruct \
    --question-file data/evaluate_final.json \
    --image-folder /path/to/coco2014 \
    --hidden-states-file outputs/qwen2_5_vl_7b/hidden_states_template1.h5 \
    --probe-answer-file outputs/qwen2_5_vl_7b/probe_template1.jsonl \
    --answer-file outputs/qwen2_5_vl_7b/steer_layer20_text.jsonl \
    --steer-layer 20 \
    --steer-direction steer_text \
    --weight 1.0 \
    --metric-normalize L2 \
    --text-template template1
```

### Expected & Reproduced Results on MC² (Table 1)

**Qwen2.5-VL-7B-Instruct (Text↑, Layer 20, `steer_text`, measured by $S_{\text{text}}$ in %):**

| Source | Sport | Attribute | Sentiment | Positional | Counting | Color | Activity | Object | **Average ($S_{\text{text}}$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paper (Table 1)** | 69.6 | 67.6 | 84.4 | 50.8 | 82.8 | 57.6 | 54.8 | 41.2 | **63.6** |
| **Reproduced (NVIDIA L20)** | 69.2 | 67.2 | 82.8 | 50.8 | 82.4 | 58.8 | 55.6 | 42.0 | **63.6** |
| **Reproduced (NVIDIA A100-80GB)** | 69.6 | 68.0 | 84.4 | 50.8 | 83.2 | 57.2 | 55.2 | 41.2 | **63.7** |

> Minor per-task fluctuations (±0.1% on overall average) across GPU architectures are expected under `bfloat16` / FlashAttention-2 inference.

- *(Optional)* The same script also supports **Qwen2-VL-7B-Instruct (Vision↑)** by setting `--model-path /path/to/Qwen2-VL-7B-Instruct --steer-layer 21 --steer-direction steer_image` (expected $S_{\text{vision}}$ = **48.1%**).










