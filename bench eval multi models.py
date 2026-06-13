import json
import os
import threading

os.environ['HF_TOKEN'] = ""
os.environ['HF_HOME'] = '/mnt/d/hf_models'                  # all HF cache → D drive
os.environ['TRANSFORMERS_CACHE'] = '/mnt/d/hf_models'        # legacy compat
os.environ['HUGGINGFACE_HUB_CACHE'] = '/mnt/d/hf_models'

import random
import pandas
from PIL import Image
import time
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    AutoProcessor,
    BitsAndBytesConfig,
)
from qwen_vl_utils import process_vision_info
import torch
import re
import ast
import gc
from huggingface_hub import snapshot_download


# ==============================================================================
# CONFIGURATION — edit this section only
# ==============================================================================

root_path       = '/mnt/d/av_bench/BDADBench'
out_path        = './VLADBench/output/'
all_task_json   = './VLADBench/new tasks.json'

# HF model cache directory on D drive (avoids filling C / WSL disk)
HF_CACHE_DIR    = '/mnt/d/hf_models'

# Each entry:
#   model_id    — HuggingFace repo ID  OR  absolute local path
#   model_name  — short label used as output JSON filename (no spaces)
#   load_in_4bit— BitsAndBytes 4-bit quantization
#   load_in_8bit— BitsAndBytes 8-bit quantization (used for InternVL3.5-8B)
#   attn_impl   — "flash_attention_2" | "eager" | None
#
# For local paths set model_id to the absolute path; snapshot_download is skipped.

MODEL_LIST = [
    {
        "model_id":     "Qwen/Qwen3-VL-4B-Instruct",
        "model_name":   "Qwen3VL_4B",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "attn_impl":    None,
    },
    {
        "model_id":     "Qwen/Qwen3-VL-2B-Instruct",
        "model_name":   "Qwen3VL_2B",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "attn_impl":    None,
    },
    {
        "model_id":     "OpenGVLab/InternVL3_5-8B",
        "model_name":   "InternVL3_5_8B_8bit",
        "load_in_4bit": False,
        "load_in_8bit": True,           # 8-bit quant as requested
        "attn_impl":    None,
    },
    {
        "model_id":     "OpenGVLab/InternVL3_5-4B",
        "model_name":   "InternVL3_5_4B",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "attn_impl":    None,
    },
    {
        "model_id":     "google/gemma-3-1b-it",
        "model_name":   "Gemma3_1B",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "attn_impl":    None,
    },
    {
        "model_id":     "google/gemma-3-4b-it",
        "model_name":   "Gemma3_4B",
        "load_in_4bit": False,
        "load_in_8bit": False,
        "attn_impl":    None,
    },
]


# ==============================================================================
# Helpers
# ==============================================================================

def is_local_path(model_id: str) -> bool:
    """True if model_id looks like a filesystem path rather than a HF repo ID."""
    return model_id.startswith('/') or model_id.startswith('.') or os.path.isdir(model_id)


def resolve_model_path(model_id: str) -> str:
    """
    Returns the local path to use for from_pretrained().
    - If it's already a local path, return as-is.
    - Otherwise return model_id (transformers will use HF_HOME cache automatically).
    """
    if is_local_path(model_id):
        return model_id
    return model_id     # transformers reads HF_HOME env var we set above


def prefetch_model(cfg: dict, result_holder: dict):
    """
    Background thread: calls snapshot_download so the next model's weights are
    fully cached on D drive before the current model finishes inference.
    result_holder['path'] is set when done; result_holder['error'] on failure.
    """
    model_id = cfg['model_id']
    if is_local_path(model_id):
        result_holder['path'] = model_id
        return
    try:
        print(f"  [prefetch] Downloading/verifying cache for: {model_id}")
        path = snapshot_download(
            repo_id=model_id,
            cache_dir=HF_CACHE_DIR,
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        )
        result_holder['path'] = path
        print(f"  [prefetch] Ready: {model_id}")
    except Exception as e:
        result_holder['error'] = str(e)
        print(f"  [prefetch] ERROR for {model_id}: {e}")


def build_quant_config(cfg: dict):
    if cfg.get('load_in_4bit'):
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    if cfg.get('load_in_8bit'):
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_model_and_processor(cfg: dict):
    model_id   = cfg['model_id']
    model_path = resolve_model_path(model_id)
    quant_cfg  = build_quant_config(cfg)
    attn_impl  = cfg.get('attn_impl')
    q_label    = "4-bit" if cfg.get('load_in_4bit') else ("8-bit" if cfg.get('load_in_8bit') else "fp16/bf16")

    print(f"\n{'='*60}")
    print(f"Loading model : {model_id}")
    print(f"Cache dir     : {HF_CACHE_DIR}")
    print(f"Quantization  : {q_label}")
    print(f"Attn impl     : {attn_impl or 'default'}")
    print(f"{'='*60}")

    load_kwargs = dict(
        pretrained_model_name_or_path=model_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE_DIR,        # explicit, in case env var isn't picked up
    )
    if quant_cfg:
        load_kwargs['quantization_config'] = quant_cfg
    if attn_impl:
        load_kwargs['attn_implementation'] = attn_impl

    model = AutoModelForImageTextToText.from_pretrained(**load_kwargs)
    model.eval()

    processor = AutoProcessor.from_pretrained(
        model_path,
        cache_dir=HF_CACHE_DIR,
        trust_remote_code=True,
    )

    return model, processor


def unload_model(model, processor):
    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("  [mem] Model unloaded, CUDA cache cleared.")


# ==============================================================================
# Inference
# ==============================================================================

def run_inference(model, processor, messages):
    """Single inference call; returns the decoded response string."""
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=1024,
            eos_token_id=processor.tokenizer.eos_token_id,
            pad_token_id=processor.tokenizer.eos_token_id,
        )

    response = processor.decode(
        output_tokens[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )
    return response


# ==============================================================================
# JSON I/O
# ==============================================================================

def load_json_data(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def save_json_data(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ==============================================================================
# Evaluation loop  (same structure as previous version)
# ==============================================================================

def run_evaluation(model, processor, model_name: str, all_tasks: dict):
    for task_name, task_data_list in all_tasks.items():
        task_dir  = os.path.join(out_path, task_name)
        out_file  = os.path.join(task_dir, f'{model_name}.json')

        saved = load_json_data(out_file)
        if saved is not None:
            task_data_list = saved   # resume from saved state

        print(f"\n--- Task: {task_name} | Model: {model_name} ---")
        start_time = time.time()

        for sample in task_data_list:
            img_path = os.path.join(root_path, sample.get('image', ''))
            if not os.path.exists(img_path):
                continue

            # Ensure prediction slots exist
            if 'prediction' not in sample or not isinstance(sample['prediction'], list):
                sample['prediction'] = [None] * len(sample.get('question', []))

            for q_ind, question in enumerate(sample.get('question', [])):
                # Skip already-answered questions
                if sample['prediction'][q_ind] is not None:
                    continue

                try:
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "You are an intelligent system to detect roadway situations "
                                "for Advanced Driving Assistance System and Autonomous Driving. "
                                "You are given image inputs captured from the seat of a driver. "
                                "Analyze and detect driving conditions for various driving decisions."
                            ),
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "url": img_path},
                                {"type": "text",  "text": question},
                            ],
                        },
                    ]

                    prediction = run_inference(model, processor, messages)
                    sample['prediction'][q_ind] = prediction
                    print(f"  Q{q_ind}: {sample['reference'][q_ind]} → {prediction}")

                except Exception as e:
                    print(f"  Inference error at q_ind={q_ind}: {e}")
                    sample['prediction'][q_ind] = f'ERROR: {e}'

        print(f"Task {task_name} done in {time.time() - start_time:.1f}s")
        save_json_data(out_file, task_data_list)


# ==============================================================================
# Main — pipeline with background prefetch of next model
# ==============================================================================

if __name__ == '__main__':
    with open(all_task_json, 'r', encoding='utf-8') as f:
        all_tasks = json.load(f)

    # Pre-warm: start downloading the FIRST model before we even enter the loop
    prefetch_holder = {}
    if not is_local_path(MODEL_LIST[0]['model_id']):
        prefetch_thread = threading.Thread(
            target=prefetch_model,
            args=(MODEL_LIST[0], prefetch_holder),
            daemon=True,
        )
        prefetch_thread.start()
        prefetch_thread.join()   # wait for first model to be ready before loading

    for i, cfg in enumerate(MODEL_LIST):
        # ── Start prefetching NEXT model in background ──────────────────────
        next_prefetch_holder = {}
        if i + 1 < len(MODEL_LIST):
            next_cfg = MODEL_LIST[i + 1]
            next_thread = threading.Thread(
                target=prefetch_model,
                args=(next_cfg, next_prefetch_holder),
                daemon=True,
            )
            next_thread.start()
            print(f"  [pipeline] Background prefetch started for: {next_cfg['model_id']}")
        else:
            next_thread = None

        # ── Load current model and run evaluation ────────────────────────────
        model, processor = load_model_and_processor(cfg)
        run_evaluation(model, processor, cfg['model_name'], all_tasks)
        unload_model(model, processor)

        # ── Wait for next prefetch to finish (if not already) ────────────────
        if next_thread is not None:
            if next_thread.is_alive():
                print("  [pipeline] Waiting for next model prefetch to complete...")
                next_thread.join()
            if 'error' in next_prefetch_holder:
                print(f"  [pipeline] WARNING: prefetch failed — will attempt live download at load time.")

    print("\n✓ All models evaluated.")