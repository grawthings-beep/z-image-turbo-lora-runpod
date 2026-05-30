# RunPod walkthrough — Z-Image Turbo LoRA

## 0. Pick a pod

- **GPU:** ≥ 48 GB VRAM (e.g. L40 / A6000 / A100) for **full precision** (best quality).
  24 GB (e.g. 4090) works if you set `QUANTIZE=true`.
- **Template:** any **PyTorch 2.5+ / CUDA 12.x** image (RunPod "PyTorch" templates).
- **Disk:** container ≥ 40 GB, network volume ≥ 100 GB (model + cache + checkpoints).

> Why this much VRAM: Z-Image Turbo is a 6B DiT and the text encoder is Qwen3-4B.
> Full precision keeps both in bf16; quantization (`QUANTIZE=true`, qfloat8) cuts
> VRAM at some quality cost.

## 1. Open a terminal in the pod and clone

```bash
cd /workspace
git clone https://github.com/grawthings-beep/z-image-turbo-lora-runpod.git
cd z-image-turbo-lora-runpod
```

## 2. Install AI-Toolkit

```bash
bash scripts/setup.sh
```

This clones `ostris/ai-toolkit` to `/workspace/ai-toolkit`, installs requirements,
and creates `/workspace/z-image-turbo-lora/{datasets/train,output}`.

## 3. Add your dataset

Upload images + matching `.txt` captions to:

```
/workspace/z-image-turbo-lora/datasets/train/
```

See [`datasets/README.md`](datasets/README.md) for captioning. Use a distinctive
non-word `TRIGGER_WORD`.

## 4. Set parameters (optional)

Defaults are good for a first run. To override, export env vars before step 5,
e.g.:

```bash
export OUTPUT_NAME=my_style
export TRIGGER_WORD=mystyl3
export LORA_RANK=32          # heavier style
export STEPS=4000
export QUANTIZE=false        # full precision (48 GB+); set true on 24 GB
```

(See [`runpod-template.env.example`](runpod-template.env.example) for all knobs.)

## 5. Train

```bash
bash scripts/train.sh
```

- First run downloads Z-Image-Turbo + Qwen3-4B + VAE + the v2 training adapter (~20 GB).
- Samples are written every `SAMPLE_EVERY` steps under the output folder — watch
  them and adopt the checkpoint **before** it overcooks.
- Checkpoints: `/workspace/z-image-turbo-lora/output/<OUTPUT_NAME>/`.

## 6. Collect & use

Final LoRA:

```
/workspace/z-image-turbo-lora/output/<OUTPUT_NAME>/<OUTPUT_NAME>.safetensors
```

It's already in `diffusion_model.` key format → drop straight into ComfyUI's
`models/loras/`. Generate with the **Z-Image Turbo** base model, your trigger in
the prompt, **8 steps, CFG ≈ 1**, LoRA strength `0.6–1.1`. Do **not** load the
training adapter at inference — it's only for training.

## Troubleshooting

| Symptom | Fix |
|---|---|
| OOM during load | `export QUANTIZE=true` (qfloat8), keep `QUANTIZE_TE=true`; lower `RESOLUTION` |
| `NaN` loss | ensure torch ≥ 2.5 (it is on the recommended templates) |
| HF download throttled | `export HF_TOKEN=hf_xxx` |
| Output looks degraded at 8 steps | you trained without the adapter — confirm `assistant_lora_path` is set |
| Result too weak / not learning | raise `LORA_RANK` (→32) or `STEPS`, or raise `LEARNING_RATE` slightly |
| Result overcooked / fried | adopt an earlier checkpoint, lower `STEPS` or `LEARNING_RATE` |
