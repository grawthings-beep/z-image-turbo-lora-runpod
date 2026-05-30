# z-image-turbo-lora-runpod

RunPod template for training **Z-Image Turbo** LoRAs with the
[Ostris AI-Toolkit](https://github.com/ostris/ai-toolkit) and the
**de-distillation training adapter**. Outputs are **ComfyUI-ready** `.safetensors`
LoRAs (saved with the `diffusion_model.` key prefix, no conversion needed).

> **Z-Image Turbo is a distilled model.** Applying LoRA gradients directly to it
> slowly *undoes the distillation* ("Turbo drift") and wrecks the few-step
> output quality. The fix — baked into this template — is Ostris's training
> adapter: it temporarily **de-distills** the transformer during the forward
> pass so your gradients land on a model that behaves like a normal diffusion
> model, then the adapter is inverted (`multiplier = -1.0`) at sample/inference
> time so the original 8-step Turbo behaviour is preserved. **Never train Turbo
> without it.**

---

## Why AI-Toolkit (not kohya/sd-scripts)?

The de-distillation training adapter for Z-Image is implemented in AI-Toolkit
(`arch: zimage`, config key `model.assistant_lora_path`). kohya `sd-scripts`
has no equivalent today, so AI-Toolkit is the correct backend for Turbo.

| Component | Value |
|---|---|
| Backend | Ostris AI-Toolkit (`arch: zimage`) |
| Base model | `Tongyi-MAI/Z-Image-Turbo` (6B single-stream DiT, Qwen3-4B text encoder) |
| Training adapter (default) | `ostris/zimage_turbo_training_adapter/zimage_turbo_training_adapter_v2.safetensors` |
| Output | ComfyUI-ready LoRA `.safetensors` |

## Defaults (style / concept LoRA, non-character)

| Param | Env var | Default | Notes |
|---|---|---|---|
| LoRA rank | `LORA_RANK` | `16` | style needs capacity; 8 is fine for a single subject, 32 for heavy styles |
| LoRA alpha | `LORA_ALPHA` | `= rank` | AI-Toolkit convention |
| Learning rate | `LEARNING_RATE` | `1e-4` | drop to `5e-5` for tighter detail |
| Steps | `STEPS` | `3000` | 15–25 clean images for a style |
| Resolution | `RESOLUTION` | `1024` | 1280/1536 also valid; match your target aspect |
| Optimizer | `OPTIMIZER` | `adamw8bit` | use `adamw` for max quality if VRAM allows |
| Quantize transformer | `QUANTIZE` | `false` | set `true` (qfloat8) only on <24 GB; costs quality |
| Quantize text encoder | `QUANTIZE_TE` | `true` | Qwen3-4B; cheap VRAM win, low quality impact |
| Adapter version | `ADAPTER_VERSION` | `v2` | `v1` = stable baseline, `v2` = newer/recommended |
| Trigger word | `TRIGGER_WORD` | _(unset)_ | use a non-word token to avoid vocab collisions |
| Save / sample every | `SAVE_EVERY` / `SAMPLE_EVERY` | `250` | pick the checkpoint *before* it overcooks |
| Sample steps / CFG | `SAMPLE_STEPS` / `GUIDANCE_SCALE` | `8` / `1.0` | Turbo is 8-step, CFG-free |

All defaults can be overridden via environment variables — see
[`runpod-template.env.example`](runpod-template.env.example).

---

## Quick start (RunPod, recommended path)

Use any RunPod **PyTorch 2.5+/CUDA 12.x** pod (≥48 GB VRAM recommended for full
precision; 24 GB works with `QUANTIZE=true`). ≥100 GB container/volume disk.

```bash
git clone https://github.com/grawthings-beep/z-image-turbo-lora-runpod.git
cd z-image-turbo-lora-runpod

# 1. install AI-Toolkit + deps
bash scripts/setup.sh

# 2. put your dataset in: $WORKSPACE/datasets/train/  (images + matching .txt captions)
#    see datasets/README.md for captioning guidance

# 3. train (models + adapter auto-download from Hugging Face on first run)
bash scripts/train.sh
```

Output LoRA: `$WORKSPACE/output/<OUTPUT_NAME>/<OUTPUT_NAME>.safetensors`.

> First run downloads ~20 GB (Z-Image-Turbo + Qwen3-4B + VAE + adapter). Set
> `HF_TOKEN` if you hit rate limits. The training adapter is fetched
> automatically from the path in `model.assistant_lora_path`.

See [`RUNPOD_STEPS.md`](RUNPOD_STEPS.md) for the full click-by-click walkthrough.

## Docker (optional)

A `Dockerfile` and a GHCR build workflow are included if you prefer a baked
image over `setup.sh`. After the first push, the action publishes
`ghcr.io/grawthings-beep/z-image-turbo-lora-runpod:cuda12.4`.

---

## Using the LoRA in ComfyUI

1. Load the **Z-Image Turbo** base model.
2. `Load LoRA` → point at your `.safetensors` (no conversion needed).
3. Put your `TRIGGER_WORD` in the prompt; LoRA strength `0.6–1.1`.
4. Generate at **8 steps, CFG ≈ 1** (Turbo defaults). The training adapter is
   *not* part of your LoRA — you never load it at inference.

## Gotchas

- **Don't skip the adapter.** Training Turbo without `assistant_lora_path` =
  degraded few-step output.
- **Quantization trades quality for VRAM.** Keep the transformer in full
  precision when you can; only the text encoder quantizes cheaply.
- **Small clean datasets beat large noisy ones.** 15–25 well-lit, varied images
  for a style; 9–15 for a tight concept.
- **Watch the samples.** With `sample_every=250` you can adopt the checkpoint
  right before it overcooks.

## Credits / sources

- [Ostris AI-Toolkit](https://github.com/ostris/ai-toolkit) — `arch: zimage`, training adapter mechanism
- [ostris/zimage_turbo_training_adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter) — de-distillation adapters (v1/v2)
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) — base model
- [Engineering notes: training a LoRA for Z-Image Turbo](https://huggingface.co/blog/content-and-code/training-a-lora-for-z-image-turbo)
