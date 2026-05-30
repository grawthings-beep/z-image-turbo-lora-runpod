# Dataset layout & captioning

Put your training data in `train/` as image + matching caption pairs:

```
train/001.png
train/001.txt
train/002.png
train/002.txt
...
```

- **Caption file** = same basename as the image, `.txt` extension, one caption per file.
- Supported image types: `.png` `.jpg` `.jpeg` `.webp`.

## How many images?

| Goal | Images | Notes |
|---|---|---|
| Tight concept / object | 9–15 | clean, consistent |
| Style | 15–25 | varied subjects, *consistent style* |

Small clean datasets beat large noisy ones.

## Captioning strategy

- **Trigger token:** use a distinctive **non-word** token (e.g. `mystyl3`, `zk_concept`)
  so it doesn't collide with the base model's vocabulary. Set it via `TRIGGER_WORD`
  (it can be auto-prepended) or write it into every caption yourself.
- **Style LoRA:** describe the *content* of each image but NOT the style itself —
  e.g. `mystyl3, a woman drinking coffee by a window`. You want the trigger to
  absorb "the style", so don't name the style in words.
- **Concept/object LoRA:** name the object with the trigger, describe context that
  you want to remain *editable* (background, pose, lighting) so the LoRA doesn't
  bake it in.
- Z-Image uses a Qwen3 text encoder and handles **natural-language captions**
  well; you don't need booru tag soup. Short, accurate sentences work great.
- `caption_dropout_rate: 0.05` (default) randomly drops captions a little to
  improve generalization.

## Resolution / aspect ratio

AI-Toolkit auto-buckets by aspect ratio. Train near the resolution and aspect
ratio you intend to generate at (`RESOLUTION`, default 1024).
