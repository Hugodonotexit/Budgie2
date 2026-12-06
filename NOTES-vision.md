# NOTES for the integrator: vision component (branch wt/vision)

## What was built
- **Budgie 1's MAE vision tower is reused in Budgie 2.** It is converted from
  `/home/hugo/ai/budgie-tower-mae2-b2/checkpoint-00433594`, step 433,594, the run's last checkpoint (stage 3e). The
  output is `/home/hugo/Budgie2-assets/vision_tower_mae.safetensors`: fp16 (exact), 158 MiB, outside git.
- **Same network.** Budgie 2's default tower is the same network as Budgie 1's, with identical names and shapes (187
  tensors, 83,019,867 parameters). The conversion is a checked copy, and the MAE decoder (6.1M) is dropped.
- **Loader API.** `vision.load_tower_weights(tower, path)` and `Budgie2ForCausalLM.add_vision(vision_config=None,
  tower_weights=None)`. The projector (5,579,264 parameters) is always new.
- **Processor resize changed to BICUBIC.** It was BILINEAR. The change matches how the MAE run resized every image
  the tower was pretrained on.
- **Processor and chat template checked** against the new tokenizer ids. A new test runs the real tokenizer through
  the chat template, the processor and model forward, with the default (full-size) vision config on the CPU. It runs
  once with a new tower and once with the converted MAE tower.

## Files
- new: `tools/convert_mae_tower.py`, `tests/test_vision_tower_weights.py`, `docs/vision.md`, `NOTES-vision.md`
- `vision.py`:
  - docstring: the tower is pretrained by Budgie 1;
  - added `TOWER_FILE_FORMAT`, `tower_shape_config`, `save_tower_weights`, `load_tower_weights` (nothing existing
    changed).
- `modeling_budgie2.py`: `add_vision` gains `tower_weights=None`, which loads the file after init and before
  `.to(device, dtype)`. Also an import.
- `processing_budgie2.py`: `image_patches` resizes BICUBIC.
- `tests/test_vision.py`: one line (the expected resize filter in `test_patches_to_image_inverts_the_processor`).

## Config fields / env switches
None added. The tower weights path is an argument only (`add_vision(tower_weights=...)`). The default path is
`convert_mae_tower.ASSETS`.

## How to run
```bash
python tools/convert_mae_tower.py                       # (re)build the asset from the newest MAE checkpoint
python tools/convert_mae_tower.py --no-convert --check IMG... --reference DIR_WITH_BUDGIE1_PACKAGE   # feature comparison
```
Budgie 1's `budgie` package no longer exists in `hsa-transformers/`. Copies are in
`hsa-transformers/gdn_v100/kda/budgie` (2026-12-01) and `hsa-transformers/backups/2026-11-13-vision-yarn/vision.py`
(the vision.py the MAE run loaded). For the check I copied the package to the scratchpad and pointed `--reference` at
the copy.

## Test results
- **Conversion checks (all passed):**
  - config equal to `DEFAULT_VISION_CONFIG["tower"]`;
  - names and shapes equal;
  - all values exactly fp16;
  - agrees with `mae.safetensors` on all 187 tensors.
- **Same features as the original encoder.** 6 real held-out images (blip3o ×2, websight, pdfa, fv_chartqa,
  groundcua), at budgets of 64, 256, 1,024 and 2,048 tokens (1,428 / 5,428 / 13,136 / 20,948 patches; the larger
  images take the sparse global path). Budgie 2's tower with the converted file against Budgie 1's `BudgieViT` with
  the checkpoint's `tower.safetensors`, fp32 on the CPU: **bitwise equal at every budget** (max |diff| 0). This held
  against both the training-era vision.py (2026-11-12) and the last one (2026-12-01).
- **Functional check.** Budgie 1's MAE decoder was rebuilt from Budgie 2's `VisionLayer` with the checkpoint's
  weights, and the converted tower put in front. Masked reconstruction loss on 16 held-out images per source at ≤
  1,024 tokens:
  - blip3o: 0.382 (random tower 0.958)
  - pdfa: 0.173 (random 0.523)
  - websight: 0.062 (random 0.499)

  These are in line with the run's 1,024-token eval: photo 0.323, document 0.183, web 0.142. The script was a
  scratchpad script and is not committed.
- **fp16 on the RTX 3060** (index 0, brief, peak 0.66 GiB) against fp32 on the CPU: mean |diff| 0.0025 at a feature
  std of 0.95, per-patch cosine ≥ 0.9976.
- **Re-checked by the resumed agent (2026-12-06 14:00):** a fresh conversion of checkpoint-00433594 gives the same
  187 tensors and metadata as the asset (the bytes differ only in the header's key order). Against Budgie 1's
  `BudgieViT` (package copy `hsa-transformers/gdn_v100/kda/budgie`, `--reference hsa-transformers/gdn_v100/kda`) on 2
  real MAE-run images at budgets 64 / 256 / 1,024 / 2,048 tokens (480 / 1,920 / 7,680 / 13,380 patches), fp32 CPU:
  bitwise equal at every budget, max |diff| 0.
- **Tests:** `tests/test_vision.py` + `tests/test_vision_tower_weights.py`: 47 passed (incl. the full-size default
  vision config with the real tokenizer and the MAE tower). Full CPU suite: see the structured report.

## Unverified / risky
- Images above 4,096 tokens (16,384 patches): the tower never saw them, and `max_image_tokens` is 8,192. The global
  layers then meet unseen positions. `rope_extension` (YaRN) exists, but its effect on these weights is untested.
- Not run: GPU training with Budgie 2's fused vision kernels and these weights. Image-text quality needs a trained
  projector.
- The BICUBIC switch changes processor pixels slightly against earlier Budgie 2 code. No Budgie 2 vision checkpoint
  exists yet, so nothing depends on it.

## What others must wire up
- **Trainer:**
  - `model.add_vision(tower_weights="/home/hugo/Budgie2-assets/vision_tower_mae.safetensors")` when image training
    starts;
  - separate parameter groups for the tower and the projector;
  - projector-only alignment first, then the tower at a low LR. Budgie 1's early-9a recipe was tower LR ×0.02 from
    step 200 with a 100-step ramp.
  - fp32 or fp16 tower weights (no bf16 on the V100s).
- **Data:** image_samples retokenized to `<|vision_start|> (cols × <|image_pad|> <|image_row|>) × rows <|vision_end|>`.
  The loader should call `processing_budgie2.image_patches` (BICUBIC) to decode the pixels.
- **README** (the previous agent's edit was reverted: the integrator owns it): the Images section currently says the
  tower and projector are "both new and trained from scratch (no pretrained encoder)", and that the 3 x 3 convs help
  "a tower trained from scratch". Change it to: the tower starts from Budgie 1's MAE-pretrained tower with
  `add_vision(tower_weights=...)` (docs/vision.md), a new tower without a file; the projector is always new (it maps
  into width 1280). Add a CHANGELOG entry too.
