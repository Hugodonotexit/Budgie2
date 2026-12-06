"""Tower weights files (vision.save_tower_weights / load_tower_weights, add_vision(tower_weights=...)), and the real
tokenizer -> processor -> model path with the default vision config, on the CPU.

The test with Budgie 1's converted MAE tower (tools/convert_mae_tower.py) needs its output file and is skipped
without it."""

import importlib.util
import pathlib

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer

from budgie2 import DEFAULT_VISION_CONFIG, Budgie2ForCausalLM, Budgie2Processor
from budgie2.configuration_budgie2 import DOC_START_ID, IMAGE_ID_KEYS, PAD_ID
from budgie2.processing_budgie2 import IMAGE_PLACEHOLDER
from budgie2.vision import TOWER_FILE_FORMAT, Budgie2ViT, load_tower_weights, save_tower_weights

from test_model import tiny_config, tiny_model
from test_vision import TINY_VISION

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_mae_tower", ROOT / "tools" / "convert_mae_tower.py")
convert_mae_tower = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_mae_tower)
MAE_TOWER = pathlib.Path(convert_mae_tower.ASSETS)


def random_tower(t, seed=0):
    """A tower with every parameter random (so a load that missed one would show)."""
    torch.manual_seed(seed)
    tower = Budgie2ViT(t)
    with torch.no_grad():
        for p in tower.parameters():
            p.copy_(torch.randn(p.shape) * 0.1)
    return tower


def test_add_vision_loads_the_tower_and_leaves_the_projector_new(tmp_path):
    src = random_tower(TINY_VISION["tower"])
    path = tmp_path / "tower.safetensors"
    save_tower_weights(src.state_dict(), path, TINY_VISION["tower"], source="test", step=7)
    model = tiny_model()
    torch.manual_seed(1)
    vision = model.add_vision(TINY_VISION, tower_weights=path)
    for k, v in src.state_dict().items():
        assert torch.equal(vision.tower.state_dict()[k], v), k
    fresh = tiny_model()
    torch.manual_seed(1)
    fresh.add_vision(TINY_VISION)                       # same seed, no file: the projector is the same new one
    for name in ("proj_norm", "fc1", "fc2"):
        for a, b in zip(getattr(vision, name).parameters(), getattr(fresh.model.vision, name).parameters()):
            assert torch.equal(a, b)
    assert not torch.equal(vision.tower.layers[0].attn.q_proj.weight, fresh.model.vision.tower.layers[0].attn.q_proj.weight)


def test_a_refused_weights_file_leaves_the_model_without_vision(tmp_path):
    t = TINY_VISION["tower"]
    path = tmp_path / "tower.safetensors"
    save_tower_weights(random_tower({**t, "window": 2, "compress": 2}).state_dict(), path, {**t, "window": 2, "compress": 2})
    model = tiny_model()
    with pytest.raises(ValueError, match="different config"):
        model.add_vision(TINY_VISION, tower_weights=path)
    assert model.model.vision is None and model.config.vision_config is None   # nothing half-added
    model.add_vision(TINY_VISION)                                              # and it can still be added


def test_fp16_file_loads_exactly_into_fp32_and_keeps_its_metadata(tmp_path):
    src = random_tower(TINY_VISION["tower"])
    half = {k: v.half() for k, v in src.state_dict().items()}
    path = tmp_path / "tower.safetensors"
    save_tower_weights(half, path, TINY_VISION["tower"], step=433594)
    tower = Budgie2ViT(TINY_VISION["tower"])
    meta = load_tower_weights(tower, path)
    assert meta["format"] == TOWER_FILE_FORMAT and meta["step"] == "433594"
    for k, v in tower.state_dict().items():
        assert v.dtype == torch.float32 and torch.equal(v, half[k].float())


def test_rope_extension_may_differ_but_nothing_else(tmp_path):
    t = TINY_VISION["tower"]
    path = tmp_path / "tower.safetensors"
    save_tower_weights(random_tower(t).state_dict(), path, t)
    yarn = {"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 16, "beta_fast": 32, "beta_slow": 1}
    load_tower_weights(Budgie2ViT({**t, "rope_extension": yarn}), path)          # positions only: accepted
    with pytest.raises(ValueError, match="different config"):
        load_tower_weights(Budgie2ViT({**t, "window": 2, "compress": 2}), path)  # same shapes, different network
    with pytest.raises(ValueError, match="different config"):
        load_tower_weights(Budgie2ViT({**t, "hidden_size": 24}), path)


def test_files_that_are_not_tower_files_or_miss_tensors_are_refused(tmp_path):
    t = TINY_VISION["tower"]
    state = random_tower(t).state_dict()
    plain = tmp_path / "plain.safetensors"
    save_file({k: v.contiguous() for k, v in state.items()}, str(plain))             # no metadata (e.g. Budgie 1's own file)
    with pytest.raises(ValueError, match="not a Budgie 2 vision tower file"):
        load_tower_weights(Budgie2ViT(t), plain)
    partial = tmp_path / "partial.safetensors"
    save_tower_weights({k: v for k, v in state.items() if not k.startswith("norm.")}, partial, t)
    with pytest.raises(RuntimeError, match="Missing key"):
        load_tower_weights(Budgie2ViT(t), partial)


def real_tokenizer_model(tower_weights=None):
    """A tiny text model on the real tokenizer's vocabulary and ids, with the default (full-size) vision config."""
    cfg = tiny_config(vocab_size=len(TOK), pad_token_id=PAD_ID, bos_token_id=DOC_START_ID, eos_token_id=DOC_START_ID)
    torch.manual_seed(0)
    model = Budgie2ForCausalLM(cfg)
    model.add_vision(None, tower_weights=tower_weights)
    return model.eval()


TOK = AutoTokenizer.from_pretrained(ROOT / "tokenizer")


@pytest.mark.parametrize("tower", ["new", pytest.param("mae", marks=pytest.mark.skipif(
    not MAE_TOWER.exists(), reason=f"{MAE_TOWER} not built (tools/convert_mae_tower.py)"))])
def test_chat_template_processor_and_model_with_the_default_vision_config(tower):
    model = real_tokenizer_model(MAE_TOWER if tower == "mae" else None)
    v = model.config.vision_config
    img, start, end, row = (v[k] for k in IMAGE_ID_KEYS)
    proc = Budgie2Processor(TOK, model.config)
    rng = np.random.default_rng(0)
    photo = Image.fromarray(rng.integers(0, 255, (120, 200, 3), dtype=np.uint8))
    page = Image.fromarray(rng.integers(0, 255, (300, 90, 3), dtype=np.uint8)).convert("L")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Compare these."}, {"type": "image"}]},
            {"role": "assistant", "content": "The first is wider."}]
    text = proc.apply_chat_template(msgs)
    assert text.startswith("<|endoftext|><|im_start|>user\n" + IMAGE_PLACEHOLDER) and text.count(IMAGE_PLACEHOLDER) == 2
    out = proc(text, images=[photo, page], add_special_tokens=False)      # the template writes <|endoftext|> itself
    ids = out["input_ids"][0].tolist()
    grids = [proc.grid(photo), proc.grid(page)]
    assert ids[0] == DOC_START_ID and ids.count(DOC_START_ID) == 1
    assert ids.count(img) == sum(r * c for r, c in grids) and ids.count(row) == sum(r for r, _ in grids)
    assert ids.count(start) == ids.count(end) == 2
    assert out["spatial_shapes"].tolist() == [[2 * r, 2 * c] for r, c in grids]
    assert min(r * c for r, c in grids) >= v["min_image_tokens"]
    inputs = {k: out[k] for k in ("input_ids", "attention_mask", "pixel_values", "pixel_attention_mask", "spatial_shapes")}
    with torch.no_grad():
        logits = model(**inputs).logits
        loss = model(**inputs, labels=out["input_ids"]).loss     # with labels the adaptive head returns the loss only
        feats = model.model.vision(out["pixel_values"], out["pixel_attention_mask"], out["spatial_shapes"])
    assert logits.shape == (1, len(ids), len(TOK)) and torch.isfinite(logits).all() and torch.isfinite(loss)
    assert feats.shape == (ids.count(img), model.config.hidden_size) and torch.isfinite(feats).all()
    if tower == "mae":
        assert int(load_tower_weights(Budgie2ViT(v["tower"]), MAE_TOWER)["step"]) > 0
