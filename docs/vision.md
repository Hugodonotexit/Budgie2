# Vision: reusing Budgie 1's MAE tower

Image input is optional (`vision_config=None` by default) and is described in `vision.py`'s docstring and the README.
This page covers where the tower's weights come from, which weights are new, and what is left before Budgie 2 can
use images.

## The tower is Budgie 1's, pretrained as a masked autoencoder

Budgie 1 pretrained its vision tower on its own, as a masked autoencoder (MAE, He et al. 2021), with
`hsa-transformers/train_tower_mae.py`. Each image kept a random 25% of its patches. The tower read only those, and a
small 4-layer decoder predicted the pixels of the dropped ones, normalised per patch. The run is
`/home/hugo/ai/budgie-tower-mae2-b2`. Its images were photos, documents, charts, web pages, desktop and mobile
screenshots, and rendered synthetic images. It planned 20M images for its square stages (128 to 512 px), then trained
step-based stages at native aspect ratios, up to 4,096 tokens (16,384 patches, about 2,048 px a side) and finished at **step 433,594** in stage 3e. Its last held-out
reconstruction losses at 4,096 tokens were:

| photo | document | chart | web | desktop | mobile | synthetic |
|---|---|---|---|---|---|---|
| 0.2845 | 0.1402 | 0.1380 | 0.1513 | 0.0650 | 0.0819 | 0.0637 |

Linear probes on an earlier checkpoint (step 187,000) gave Imagenette 87.2% and RVL-CDIP 63.2%.

Budgie 2's default tower (`DEFAULT_VISION_CONFIG["tower"]`, `vision.Budgie2ViT`) is the same network: width 768, 12
layers, 8 heads of 128, the deep FFN 768 → 1024 → 1024 → 1024 → 768, 16 px patches, a conv stem 64/128/256, 3 × 3
depthwise convs, 16 × 16 windows, and every 4th layer global (dense up to 1,536 patches, compressed + selected above).
The parameter names are the same too, so the conversion is a checked copy. It has 83.0M parameters.

## Converting

```bash
python tools/convert_mae_tower.py          # newest checkpoint-* of the MAE run -> /home/hugo/Budgie2-assets/vision_tower_mae.safetensors
python tools/convert_mae_tower.py --check img1.jpg img2.png --reference DIR   # also compare features with Budgie 1's encoder
```

The tool picks the newest complete `checkpoint-<step>` and reads its `tower.safetensors` and `config.json`. It
refuses to write the file unless all of these hold:

- the tower config equals Budgie 2's default (`rope_extension` aside);
- the 187 names and shapes equal `Budgie2ViT`'s;
- every value is exactly representable in fp16;
- the values agree with the tower inside `mae.safetensors`.

The fp16 check holds because the run trained fp16 weights with no fp32 master copy, and `tower.safetensors` is those
weights upcast. The MAE decoder (6.1M parameters) is dropped.

The output is 158 MiB, stored as fp16, which is exact. It goes outside git. Its safetensors metadata records:

- `format = budgie2-vision-tower`;
- the tower config as JSON;
- the source checkpoint, the SHA-256 of its `tower.safetensors`, and the step.

## Loading

```python
model.add_vision(tower_weights="/home/hugo/Budgie2-assets/vision_tower_mae.safetensors")   # tower loaded, projector new
# or, on an existing tower:
from budgie2.vision import load_tower_weights
meta = load_tower_weights(model.model.vision.tower, path)      # -> metadata: source, step, ...
```

`load_tower_weights` checks four things. The file must have the format tag. It must have been trained with the same
tower config; `rope_extension` may differ, since it sets positions for larger images and changes no weight. It must
hold exactly the tower's tensors, and the shapes must match. Values are cast to the tower's dtype and device. Once a
model with vision is saved, `from_pretrained` restores the tower from the checkpoint as usual, so the file is only
needed the first time.

## Which weights are new

| part | parameters | starts from |
|---|---|---|
| tower (`model.vision.tower`) | 83,019,867 | Budgie 1's MAE tower, step 433,594 |
| projector (`proj_norm` LayerNorm 3072, `fc1` 3072 → 1280, `fc2` 1280 → 1280) | 5,579,264 | new: maps the pixel-shuffled tower output into Budgie 2's residual width 1280 |
| embeddings of `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|image_row|>` | rows of the text embedding | the text model's (`<|image_pad|>` rows are replaced by image features; the others are learned with the text model) |

## Preprocessing matches the pretraining

The processor turns pixels into [-1, 1] as `x / 127.5 - 1` and flattens each 16 × 16 patch as (y, x, channel),
row-major. Both are as the MAE run did it. Images are resized with PIL's **bicubic** filter, as the MAE run resized
every image. This was bilinear until 2026-12-06, and Budgie 1's language-model stages also used bilinear.

## Verification (2026-12-06)

- **Same features as the original encoder.** The check used 6 real held-out images (shard 0 of blip3o ×2, websight,
  pdfa, fv_chartqa and groundcua). It ran the converted tower in Budgie 2 against Budgie 1's `BudgieViT` with the
  checkpoint's `tower.safetensors`, both fp32 on the CPU. Each budget was one padded batch, at 64, 256, 1,024 and
  2,048 tokens (1,428 to 20,948 patches). Above 1,536 patches an image goes through the sparse global path. The output
  was **bitwise equal** at every budget (max |diff| 0, features up to 19.1 in magnitude). It was compared with two
  versions of Budgie 1's vision.py: the one the MAE run loaded (backup of 2026-11-12) and the last one (2026-12-01).
- **The tower still does its job.** Budgie 1's MAE decoder was rebuilt from Budgie 2's `VisionLayer` with the
  checkpoint's decoder weights, and the converted tower was put in front of it. On 16 held-out images per source at
  ≤ 1,024 tokens with 75% masking, the reconstruction loss was:

  | source | converted tower | random tower |
  |---|---|---|
  | blip3o photos | 0.382 | 0.958 |
  | pdfa documents | 0.173 | 0.523 |
  | websight pages | 0.062 | 0.499 |

  These are in line with the run's eval at 1,024 tokens: photo 0.323, document 0.183 and web 0.142, averaged over
  each kind's sources.
- **fp16 on a GPU (RTX 3060)** stays within fp16 rounding of the fp32 CPU features: mean |diff| 0.0025 at a feature
  std of 0.95, and per-patch cosine ≥ 0.9976.

## What remains

1. **Train the projector against Budgie 2.** Budgie 1 planned two steps (stage 9a and its early PC run). First the
   projector trains alone, on captions and page text, with everything else frozen. Then the tower is unfrozen at a
   small LR: early 9a used ×0.02 of the vision LR, from step 200, with a 100-step ramp. The trainer has to:
   - call `add_vision(tower_weights=...)`;
   - give the tower and the projector their own parameter groups and freezing;
   - keep the tower's master weights in fp32 or fp16. The V100s have no bf16.
2. **Image data.** The data component retokenizes Budgie 1's `image_samples` text into Budgie 2's ids:
   `<|vision_start|> (cols × <|image_pad|> <|image_row|>) × rows <|vision_end|>`. At training time the loader decodes
   the pixels with `processing_budgie2.image_patches`, so they are resized bicubic as above.
3. **Images above 4,096 tokens.** The tower never saw more than 16,384 patches (128 a side), but `max_image_tokens`
   is 8,192. The windowed layers do not care, because their offsets never exceed 15. The global layers would see row
   and column positions past the trained range. `tower.rope_extension` (YaRN over both axes, global layers only) is
   available, but its effect on these weights is not measured. Before relying on 8,192-token images, measure the
   reconstruction loss or downstream accuracy there with and without it.
4. **Not run with these weights:** training on a GPU with Budgie 2's fused kernels (xformers windows, FlexAttention
   sparse global, causal-conv1d), and image-text quality, which needs the trained projector.
