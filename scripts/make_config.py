#!/usr/bin/env python3
"""Generate an AI-Toolkit job config (YAML) for Z-Image Turbo LoRA training.

Everything is driven by environment variables so the same image/script can be
reused on RunPod without editing files. Prints the path of the written config.
"""
import os

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML is required (it ships with AI-Toolkit). Run scripts/setup.sh first.")


def env(key, default=None):
    val = os.environ.get(key)
    return val if val not in (None, "") else default


def as_bool(val, default=False):
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


WORKSPACE = env("WORKSPACE", "/workspace/z-image-turbo-lora")
OUTPUT_NAME = env("OUTPUT_NAME", "z_image_turbo_lora")
DATASET_DIR = env("DATASET_DIR", os.path.join(WORKSPACE, "datasets", "train"))
OUTPUT_DIR = env("OUTPUT_DIR", os.path.join(WORKSPACE, "output"))

RESOLUTION = int(env("RESOLUTION", "1024"))
RANK = int(env("LORA_RANK", "16"))
ALPHA = int(env("LORA_ALPHA", str(RANK)))
LR = float(env("LEARNING_RATE", "1e-4"))
STEPS = int(env("STEPS", "3000"))
BATCH_SIZE = int(env("BATCH_SIZE", "1"))
GRAD_ACCUM = int(env("GRAD_ACCUM", "1"))
SAVE_EVERY = int(env("SAVE_EVERY", "250"))
SAMPLE_EVERY = int(env("SAMPLE_EVERY", "250"))
MAX_SAVES = int(env("MAX_SAVES", "8"))
OPTIMIZER = env("OPTIMIZER", "adamw8bit")
CAPTION_EXT = env("CAPTION_EXT", "txt")
CAPTION_DROPOUT = float(env("CAPTION_DROPOUT", "0.05"))
TRIGGER_WORD = env("TRIGGER_WORD")  # optional

# --- Z-Image Turbo specifics --------------------------------------------------
MODEL_PATH = env("MODEL_PATH", "Tongyi-MAI/Z-Image-Turbo")
ADAPTER_VERSION = env("ADAPTER_VERSION", "v2")  # v1 | v2
ADAPTER_PATH = env(
    "ASSISTANT_LORA_PATH",
    "ostris/zimage_turbo_training_adapter/"
    f"zimage_turbo_training_adapter_{ADAPTER_VERSION}.safetensors",
)
QUANTIZE = as_bool(env("QUANTIZE", "false"))      # transformer; off = best quality
QUANTIZE_TE = as_bool(env("QUANTIZE_TE", "true"))  # Qwen3-4B text encoder
QTYPE = env("QTYPE", "qfloat8")

# --- sampling -----------------------------------------------------------------
SAMPLE_STEPS = int(env("SAMPLE_STEPS", "8"))       # Turbo is an 8-step model
GUIDANCE = float(env("GUIDANCE_SCALE", "1.0"))     # Turbo is CFG-free
SEED = int(env("SEED", "42"))

_default_prompts = [
    "a photo of [trigger]",
    "[trigger], cinematic lighting, highly detailed",
]
_prompts_env = env("SAMPLE_PROMPTS")
PROMPTS = [p.strip() for p in _prompts_env.split("|") if p.strip()] if _prompts_env else _default_prompts

process = {
    "type": "sd_trainer",
    "training_folder": OUTPUT_DIR,
    "device": "cuda:0",
    "network": {"type": "lora", "linear": RANK, "linear_alpha": ALPHA},
    "save": {
        "dtype": "float16",
        "save_every": SAVE_EVERY,
        "max_step_saves_to_keep": MAX_SAVES,
        "push_to_hub": False,
    },
    "datasets": [
        {
            "folder_path": DATASET_DIR,
            "caption_ext": CAPTION_EXT,
            "caption_dropout_rate": CAPTION_DROPOUT,
            "cache_latents_to_disk": True,
            "resolution": [RESOLUTION],
        }
    ],
    "train": {
        "batch_size": BATCH_SIZE,
        "steps": STEPS,
        "gradient_accumulation_steps": GRAD_ACCUM,
        "train_unet": True,
        "train_text_encoder": False,
        "gradient_checkpointing": True,
        "noise_scheduler": "flowmatch",
        "optimizer": OPTIMIZER,
        "lr": LR,
        "dtype": "bf16",
    },
    "model": {
        "name_or_path": MODEL_PATH,
        "extras_name_or_path": MODEL_PATH,  # tokenizer / Qwen3 text encoder / VAE live here
        "arch": "zimage",
        "assistant_lora_path": ADAPTER_PATH,  # <-- de-distillation training adapter
        "quantize": QUANTIZE,
        "quantize_te": QUANTIZE_TE,
        "qtype_te": QTYPE,
    },
    "sample": {
        "sampler": "flowmatch",
        "sample_every": SAMPLE_EVERY,
        "width": RESOLUTION,
        "height": RESOLUTION,
        "prompts": PROMPTS,
        "neg": "",
        "seed": SEED,
        "walk_seed": True,
        "guidance_scale": GUIDANCE,
        "sample_steps": SAMPLE_STEPS,
    },
}

if TRIGGER_WORD:
    process["trigger_word"] = TRIGGER_WORD

config = {
    "job": "extension",
    "config": {"name": OUTPUT_NAME, "process": [process]},
    "meta": {"name": OUTPUT_NAME, "version": "1.0"},
}

out_path = env("CONFIG_OUT", os.path.join(WORKSPACE, "run_config.yaml"))
os.makedirs(os.path.dirname(out_path), exist_ok=True)
with open(out_path, "w") as f:
    yaml.dump(config, f, sort_keys=False, default_flow_style=False)

print(out_path)
