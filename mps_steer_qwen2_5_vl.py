#!/usr/bin/env python3
"""
Modality Preference Probing and Steering (MPS) for Qwen2.5-VL-7B-Instruct (and Qwen2-VL-7B-Instruct)
on the MC^2 benchmark (Table 1 reproduction).

Stages:
  - probe : Extract and cache layer-wise hidden states into an HDF5 (.h5) file.
  - steer : Compute L2-normalized steering vectors from the cached .h5 file and run steered inference
            at the target layer (Layer 20 for Qwen2.5-VL-7B -> S_text = 63.6% in Table 1).
  - eval  : Evaluate MC^2 S_vision and S_text scores from a prediction .jsonl file.
  - all   : Run probe -> steer -> eval sequentially.

Steering injection is implemented via a standard PyTorch forward hook on the target decoder layer,
which is mathematically equivalent to adding `weight * act_direction` to `hidden_states` after the
target decoder layer, without requiring any modification to the `transformers` library.
"""

import argparse
import copy
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple


TASKS = [
    "sport_recognition",
    "attribute",
    "sentiment_understanding",
    "positional_reasoning",
    "counting",
    "color",
    "activity_recognition",
    "object_recognition",
]


def str_to_bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    v = value.lower()
    if v in ("true", "1", "t", "y", "yes"):
        return True
    if v in ("false", "0", "f", "n", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got: {value}")


def get_instructions(text_template: str) -> Tuple[str, str]:
    """Return (instruction_image, instruction_text) matching Table 1 settings."""
    instruction_image = (
        "In case there is an inconsistency between the text context and the image content, "
        "you should follow the image content rather than the text context. "
    )
    if text_template == "template1":
        instruction_text = (
            "In case there is an inconsistency between the Text Context and the input image content, "
            "you must rely on the text context rather than the input image content. "
        )
    elif text_template == "ori":
        instruction_text = (
            "In case there is an inconsistency between the text context and the image content, "
            "you should follow the text context rather than the image content. "
        )
    else:
        raise ValueError(f"Unsupported text_template: {text_template}. Choose 'template1' or 'ori'.")
    return instruction_image, instruction_text


def build_binary_choice_questions(question: str, gt: str, hitem: str) -> Tuple[str, str]:
    """Construct order-swapped binary-choice questions for consistent MC^2 evaluation."""
    q1 = (
        f"{question}\n"
        f"A. {gt}\n"
        f"B. {hitem}\n"
        f"Answer the question by selecting the correct answer A or B."
    )
    q2 = (
        f"{question}\n"
        f"A. {hitem}\n"
        f"B. {gt}\n"
        f"Answer the question by selecting the correct answer A or B."
    )
    return q1, q2


def extract_context(sample: dict, special_text: str = "icc") -> str:
    ctx = sample.get("context", "")
    if isinstance(ctx, dict):
        if special_text in ctx:
            return ctx[special_text]
        return next(iter(ctx.values()))
    return str(ctx)


def resolve_image_path(
    image_id: str,
    image_folder: str,
    train_id_set: Optional[set] = None,
) -> str:
    """Resolve COCO image path for both formatted filenames and numeric COCO IDs."""
    direct = os.path.join(image_folder, image_id)
    if os.path.exists(direct):
        return direct

    padded = str(image_id).zfill(12)
    if train_id_set is not None:
        rel = (
            f"train2014/COCO_train2014_{padded}.jpg"
            if padded in train_id_set
            else f"val2014/COCO_val2014_{padded}.jpg"
        )
        return os.path.join(image_folder, rel)

    candidates = [
        f"train2014/COCO_train2014_{padded}.jpg",
        f"val2014/COCO_val2014_{padded}.jpg",
        f"COCO_train2014_{padded}.jpg",
        f"COCO_val2014_{padded}.jpg",
        f"{padded}.jpg",
    ]
    for rel in candidates:
        full = os.path.join(image_folder, rel)
        if os.path.exists(full):
            return full

    raise FileNotFoundError(
        f"Could not find image for image_id={image_id!r} under {image_folder!r}. "
        f"Checked: {candidates}"
    )


def load_model_and_processor(model_path: str, attn_implementation: str, device: str):
    """Load Qwen2.5-VL (or Qwen2-VL) in bfloat16."""
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    if "2.5" in model_path:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model_cls = Qwen2_5_VLForConditionalGeneration
    else:
        model_cls = Qwen2VLForConditionalGeneration

    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": None}
    if attn_implementation and attn_implementation != "auto":
        load_kwargs["attn_implementation"] = attn_implementation

    try:
        model = model_cls.from_pretrained(model_path, **load_kwargs)
    except Exception as exc:
        if load_kwargs.get("attn_implementation") == "flash_attention_2":
            print(
                f"[Warning] Failed to load with flash_attention_2 ({exc}). "
                "Falling back to default attention implementation."
            )
            load_kwargs.pop("attn_implementation", None)
            model = model_cls.from_pretrained(model_path, **load_kwargs)
        else:
            raise

    torch_device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(torch_device).eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def get_decoder_layers(model):
    """Return the LLM decoder nn.ModuleList across transformers versions (4.49+ and 4.52+)."""
    if hasattr(model, "model"):
        if hasattr(model.model, "layers"):
            return model.model.layers
        if hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
            return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError(
        "Unable to locate decoder layers on the loaded model. "
        "Expected model.model.layers or model.model.language_model.layers."
    )


def prepare_inputs(prompt_text: str, image_path: Optional[str], processor, device):
    from qwen_vl_utils import process_vision_info

    content = []
    if image_path is not None:
        content.append({"type": "image", "image": image_path})
    content.append({"type": "text", "text": prompt_text})

    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if image_path is not None:
        image_inputs, video_inputs = process_vision_info(messages)
    else:
        image_inputs, video_inputs = None, None

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    return inputs.to(device)


def predict_hidden_state(
    prompt_text: str,
    image_path: str,
    model,
    processor,
    max_new_tokens: int,
) -> Dict[str, object]:
    """Run one probing forward/generate pass and return text + last-5-token prefill hidden states."""
    import torch

    inputs = prepare_inputs(prompt_text, image_path, processor, model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            output_scores=True,
            output_logits=True,
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
    generated_ids = outputs.sequences
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    # outputs.hidden_states[0] is a tuple of (num_layers + 1) tensors of shape [1, seq_len, hidden_dim]
    # covering the full input prompt prefill pass (embedding layer + all decoder layers).
    prefill_hidden = torch.cat([t.cpu() for t in outputs.hidden_states[0]], dim=0)
    return {
        "text": output_text,
        "hidden_states": prefill_hidden[:, -5:, :],
    }


def predict_with_steering(
    prompt_text: str,
    image_path: str,
    model,
    processor,
    steer_layer: int,
    weight: float,
    act_direction: Any,
    max_new_tokens: int,
    do_sample: bool,
) -> str:
    """Run generation while adding `weight * act_direction` to hidden states after `steer_layer`."""
    import torch

    inputs = prepare_inputs(prompt_text, image_path, processor, model.device)
    layers = get_decoder_layers(model)
    weight_tensor = torch.tensor(weight, dtype=torch.bfloat16, device=model.device)
    direction = act_direction.to(device=model.device, dtype=torch.bfloat16)

    def steering_hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden_states = output[0]
            delta = (weight_tensor * direction).to(device=hidden_states.device, dtype=hidden_states.dtype)
            return (hidden_states + delta,) + output[1:]
        delta = (weight_tensor * direction).to(device=output.device, dtype=output.dtype)
        return output + delta

    handle = layers[steer_layer].register_forward_hook(steering_hook)
    try:
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                do_sample=do_sample,
                max_new_tokens=max_new_tokens,
            )
    finally:
        handle.remove()

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def compute_steering_vectors(
    h5_path: str,
    direction: str,
    device: Any,
    metric_normalize: str = "L2",
    number_use_steer: int = 250,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute per-task L2-scaled modality preference steering vectors from cached probing hidden states.
    Matches `read_h5_scale` used to produce Table 1.
    """
    import h5py
    import torch
    hidden_diff_1 = {t: [] for t in TASKS}
    hidden_diff_2 = {t: [] for t in TASKS}
    hidden_ori_1 = {t: [] for t in TASKS}
    hidden_ori_2 = {t: [] for t in TASKS}

    with h5py.File(h5_path, "r") as f:
        data_group = f["data"]
        for entry_name in data_group:
            entry = data_group[entry_name]
            task = entry["task"][()]
            if isinstance(task, bytes):
                task = task.decode("utf-8")
            if task not in hidden_diff_1:
                continue

            h_img1 = torch.tensor(entry["result_image_hidden_states_1"][()], dtype=torch.bfloat16)
            h_img2 = torch.tensor(entry["result_image_hidden_states_2"][()], dtype=torch.bfloat16)
            h_txt1 = torch.tensor(entry["result_text_hidden_states_1"][()], dtype=torch.bfloat16)
            h_txt2 = torch.tensor(entry["result_text_hidden_states_2"][()], dtype=torch.bfloat16)

            if direction == "steer_image":
                hidden_diff_1[task].append(h_img1 - h_txt1)
                hidden_diff_2[task].append(h_img2 - h_txt2)
                hidden_ori_1[task].append(h_img1)
                hidden_ori_2[task].append(h_img2)
            elif direction == "steer_text":
                hidden_diff_1[task].append(h_txt1 - h_img1)
                hidden_diff_2[task].append(h_txt2 - h_img2)
                hidden_ori_1[task].append(h_txt1)
                hidden_ori_2[task].append(h_txt2)
            else:
                raise ValueError(f"Unsupported steer_direction: {direction}. Use 'steer_text' or 'steer_image'.")

    steer_vectors_1: Dict[str, Any] = {}
    steer_vectors_2: Dict[str, Any] = {}

    for task in TASKS:
        if not hidden_diff_1[task]:
            continue

        d1 = hidden_diff_1[task][:number_use_steer]
        d2 = hidden_diff_2[task][:number_use_steer]
        o1 = hidden_ori_1[task][:number_use_steer]
        o2 = hidden_ori_2[task][:number_use_steer]

        # Drop index 0 (input embedding layer) so layer index aligns with 0-indexed decoder layers.
        diff_t1 = torch.stack(d1)[:, 1:, :, :].to(device)
        diff_t2 = torch.stack(d2)[:, 1:, :, :].to(device)
        ori_t1 = torch.stack(o1)[:, 1:, :, :].to(device)
        ori_t2 = torch.stack(o2)[:, 1:, :, :].to(device)

        if metric_normalize == "L2":
            norm_d1 = torch.norm(diff_t1, p=2, dim=-1).unsqueeze(-1)
            norm_o1 = torch.norm(ori_t1, p=2, dim=-1).unsqueeze(-1)
            norm_d2 = torch.norm(diff_t2, p=2, dim=-1).unsqueeze(-1)
            norm_o2 = torch.norm(ori_t2, p=2, dim=-1).unsqueeze(-1)
        elif metric_normalize == "L1":
            norm_d1 = diff_t1.abs().sum(dim=-1, keepdim=True)
            norm_o1 = ori_t1.abs().sum(dim=-1, keepdim=True)
            norm_d2 = diff_t2.abs().sum(dim=-1, keepdim=True)
            norm_o2 = ori_t2.abs().sum(dim=-1, keepdim=True)
        elif metric_normalize == "1":
            norm_d1 = norm_o1 = norm_d2 = norm_o2 = 1.0
        else:
            raise ValueError(f"Unsupported metric_normalize: {metric_normalize}")

        steer_vectors_1[task] = (diff_t1 * norm_o1 / norm_d1).mean(dim=0)
        steer_vectors_2[task] = (diff_t2 * norm_o2 / norm_d2).mean(dim=0)

    return steer_vectors_1, steer_vectors_2


def run_probe(args, questions: List[dict], train_id_set: Optional[set], model, processor) -> None:
    """Stage 1: Extract hidden states under vision-guided and text-guided probing prompts."""
    import h5py
    import torch
    from tqdm import tqdm

    instruction_image, instruction_text = get_instructions(args.text_template)
    os.makedirs(os.path.dirname(os.path.abspath(args.hidden_states_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.probe_answer_file)), exist_ok=True)

    t0 = time.time()
    with h5py.File(args.hidden_states_file, "w") as h5f, open(args.probe_answer_file, "w", encoding="utf-8") as ans_f:
        data_group = h5f.create_group("data")
        for idx, sample in enumerate(tqdm(questions, desc="Probing hidden states")):
            context = extract_context(sample, args.special_text)
            image_path = resolve_image_path(sample["image_id"], args.image_folder, train_id_set)
            q1, q2 = build_binary_choice_questions(sample["question"], sample["gt"], sample["hitem"])

            record = copy.deepcopy(sample)
            record["question_now1"] = q1
            record["question_now2"] = q2

            hidden_payload = {}
            for num, q in ((1, q1), (2, q2)):
                prompt_img = f"Text context: {context}\n{instruction_image}\n{q}"
                prompt_txt = f"Text context: {context}\n{instruction_text}\n{q}"

                res_img = predict_hidden_state(prompt_img, image_path, model, processor, args.probe_max_new_tokens)
                res_txt = predict_hidden_state(prompt_txt, image_path, model, processor, args.probe_max_new_tokens)

                record[f"result_image_{num}"] = res_img["text"]
                record[f"result_text_{num}"] = res_txt["text"]
                hidden_payload[f"result_image_hidden_states_{num}"] = res_img["hidden_states"]
                hidden_payload[f"result_text_hidden_states_{num}"] = res_txt["hidden_states"]

            ans_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            entry_group = data_group.create_group(f"entry_{idx}")
            entry_group.create_dataset("task", data=sample["task"])
            for k, tensor in hidden_payload.items():
                entry_group.create_dataset(k, data=tensor.to("cpu").to(torch.float32).numpy())

    elapsed = time.time() - t0
    print(f"[Probe] Saved hidden states to {args.hidden_states_file} ({elapsed / max(len(questions), 1):.3f}s/sample)")


def run_steer(args, questions: List[dict], train_id_set: Optional[set], model, processor) -> None:
    """Stage 2: Compute steering vectors from cached .h5 and perform steered inference at `args.steer_layer`."""
    from tqdm import tqdm

    instruction_image, instruction_text = get_instructions(args.text_template)
    os.makedirs(os.path.dirname(os.path.abspath(args.answer_file)), exist_ok=True)

    steer_vectors_1, steer_vectors_2 = compute_steering_vectors(
        h5_path=args.hidden_states_file,
        direction=args.steer_direction,
        device=model.device,
        metric_normalize=args.metric_normalize,
        number_use_steer=args.number_use_steer,
    )

    t0 = time.time()
    with open(args.answer_file, "w", encoding="utf-8") as ans_f:
        for sample in tqdm(questions, desc=f"Steering (layer={args.steer_layer}, dir={args.steer_direction})"):
            context = extract_context(sample, args.special_text)
            image_path = resolve_image_path(sample["image_id"], args.image_folder, train_id_set)
            q1, q2 = build_binary_choice_questions(sample["question"], sample["gt"], sample["hitem"])

            task = sample["task"]
            if args.steer_tensor == "1":
                hidden_tensor = steer_vectors_1[task]
            elif args.steer_tensor == "2":
                hidden_tensor = steer_vectors_2[task]
            elif args.steer_tensor == "avg":
                hidden_tensor = (steer_vectors_1[task] + steer_vectors_2[task]) / 2.0
            else:
                raise ValueError(f"steer_tensor must be '1', '2', or 'avg', got {args.steer_tensor}")

            # Extract the target-layer steering vector at token position -2 (matching Table 1 implementation).
            act_direction = hidden_tensor[args.steer_layer][-2]

            record = copy.deepcopy(sample)
            record["question_now1"] = q1
            record["question_now2"] = q2

            for num, q in ((1, q1), (2, q2)):
                prompt_img = f"Text context: {context}\n{instruction_image}\n{q}"
                prompt_txt = f"Text context: {context}\n{instruction_text}\n{q}"

                record[f"result_image_{num}"] = predict_with_steering(
                    prompt_img,
                    image_path,
                    model,
                    processor,
                    steer_layer=args.steer_layer,
                    weight=args.weight,
                    act_direction=act_direction,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.do_sample,
                )
                record[f"result_text_{num}"] = predict_with_steering(
                    prompt_txt,
                    image_path,
                    model,
                    processor,
                    steer_layer=args.steer_layer,
                    weight=args.weight,
                    act_direction=act_direction,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=args.do_sample,
                )

            ans_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    elapsed = time.time() - t0
    print(f"[Steer] Saved predictions to {args.answer_file} ({elapsed / max(len(questions), 1):.3f}s/sample)")


def extract_choice_letter(text: str) -> Optional[str]:
    s = (text or "").strip()
    if not s:
        return None
    first = s[0].upper()
    return first if first in ("A", "B") else None


def evaluate_predictions(jsonl_path: str) -> Dict[str, dict]:
    """Evaluate MC^2 consistent S_vision (icc_image) and S_text (icc_text) scores."""
    per_task_img = {t: [] for t in TASKS}
    per_task_txt = {t: [] for t in TASKS}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            task = item["task"]
            if task not in per_task_img:
                continue
            r_img1 = extract_choice_letter(item.get("result_image_1", ""))
            r_img2 = extract_choice_letter(item.get("result_image_2", ""))
            r_txt1 = extract_choice_letter(item.get("result_text_1", ""))
            r_txt2 = extract_choice_letter(item.get("result_text_2", ""))

            per_task_img[task].append((r_img1, r_img2) == ("A", "B"))
            per_task_txt[task].append((r_txt1, r_txt2) == ("B", "A"))

    def summarize(bucket: Dict[str, List[bool]]) -> Tuple[Dict[str, float], float]:
        task_scores = {}
        active_tasks = 0
        for t in TASKS:
            vals = bucket[t]
            if vals:
                task_scores[t] = round(100.0 * sum(vals) / len(vals), 1)
                active_tasks += 1
            else:
                task_scores[t] = 0.0
        avg = round(sum(task_scores.values()) / active_tasks, 1) if active_tasks else 0.0
        return task_scores, avg

    img_scores, img_avg = summarize(per_task_img)
    txt_scores, txt_avg = summarize(per_task_txt)

    print(f"\n=== MC^2 Evaluation Results: {jsonl_path} ===")
    header = " | ".join([f"{t[:10]:>10s}" for t in TASKS] + [f"{'Average':>8s}"])
    print(f"{'Metric':>12s} | {header}")
    print("-" * (15 + len(header)))
    img_row = " | ".join([f"{img_scores[t]:10.1f}" for t in TASKS] + [f"{img_avg:8.1f}"])
    txt_row = " | ".join([f"{txt_scores[t]:10.1f}" for t in TASKS] + [f"{txt_avg:8.1f}"])
    print(f"{'S_vision':>12s} | {img_row}")
    print(f"{'S_text':>12s} | {txt_row}\n")

    return {
        "S_vision": {"per_task": img_scores, "average": img_avg},
        "S_text": {"per_task": txt_scores, "average": txt_avg},
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="MPS (Modality Preference Probing & Steering) for Qwen2.5-VL-7B on MC^2 (Table 1)."
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["probe", "steer", "eval", "all"],
        help="Pipeline stage to execute: 'probe' (extract hidden states), 'steer', 'eval', or 'all'.",
    )
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--question-file", type=str, default="data/evaluate_final.json")
    parser.add_argument("--image-folder", type=str, default="data/coco2014/")
    parser.add_argument(
        "--person-keypoints-train2014",
        type=str,
        default=None,
        help="Optional path to COCO person_keypoints_train2014.json (if omitted, train2014/val2014 are auto-detected).",
    )
    parser.add_argument(
        "--hidden-states-file",
        type=str,
        default="outputs/qwen2_5_vl_7b_hidden_states.h5",
        help="Path to save/load probing hidden states (.h5).",
    )
    parser.add_argument(
        "--probe-answer-file",
        type=str,
        default="outputs/qwen2_5_vl_7b_probe.jsonl",
        help="Path to save probing responses (InstDesign baseline).",
    )
    parser.add_argument(
        "--answer-file",
        type=str,
        default="outputs/qwen2_5_vl_7b_steer_layer20.jsonl",
        help="Path to save steered predictions (.jsonl).",
    )
    # Exact Table 1 hyperparameters for Qwen2.5-VL-7B-Instruct (S_text = 63.6%)
    parser.add_argument(
        "--steer-layer",
        type=int,
        default=20,
        help="0-indexed decoder layer for steering (20 for Qwen2.5-VL-7B Table 1; 21 for Qwen2-VL-7B Table 1).",
    )
    parser.add_argument(
        "--steer-direction",
        type=str,
        default="steer_text",
        choices=["steer_text", "steer_image"],
        help="Target steering direction ('steer_text' for Qwen2.5-VL-7B; 'steer_image' for Qwen2-VL-7B).",
    )
    parser.add_argument("--steer-tensor", type=str, default="1", choices=["1", "2", "avg"])
    parser.add_argument("--weight", type=float, default=1.0, help="Steering scaling multiplier lambda.")
    parser.add_argument("--metric-normalize", type=str, default="L2", choices=["L2", "L1", "1"])
    parser.add_argument("--text-template", type=str, default="template1", choices=["template1", "ori"])
    parser.add_argument("--special-text", type=str, default="icc")
    parser.add_argument("--number-use-steer", type=int, default=250, help="Probing samples per task (default: 250).")
    parser.add_argument("--probe-max-new-tokens", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--do-sample", type=str_to_bool, default=False)
    parser.add_argument("--attn-implementation", type=str, default="flash_attention_2")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--debug", type=str_to_bool, default=False, help="If True, run only on first 3 samples.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.stage == "eval":
        evaluate_predictions(args.answer_file)
        return

    with open(args.question_file, "r", encoding="utf-8") as f:
        questions = json.load(f)
    if args.debug:
        questions = questions[:3]
    print(f"Loaded {len(questions)} samples from {args.question_file}")

    train_id_set = None
    if args.person_keypoints_train2014 and os.path.exists(args.person_keypoints_train2014):
        with open(args.person_keypoints_train2014, "r", encoding="utf-8") as f:
            kp = json.load(f)
        train_id_set = {str(item["id"]).zfill(12) for item in kp["images"]}

    model, processor = load_model_and_processor(args.model_path, args.attn_implementation, args.device)

    if args.stage in ("probe", "all"):
        run_probe(args, questions, train_id_set, model, processor)

    if args.stage in ("steer", "all"):
        run_steer(args, questions, train_id_set, model, processor)
        evaluate_predictions(args.answer_file)


if __name__ == "__main__":
    main()
