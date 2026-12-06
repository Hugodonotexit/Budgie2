"""The llama.cpp teacher (kd/teacher_llamacpp.py): its ctypes struct layouts against include/llama.h, compiled with the
C compiler (skipped without gcc or the llama.cpp checkout). The model itself is exercised on a GPU by hand
(docs/distillation.md: `teacher_server.py ppl` and `bench`), not here: it needs 36 GB of GGUF and minutes to load."""

import ctypes
import pathlib
import shutil
import subprocess

import pytest

from budgie2.kd.teacher_llamacpp import DEFAULT_LIB, BuftOverride, ContextParams, ModelParams

INCLUDE = pathlib.Path(DEFAULT_LIB).parents[2] / "include"
GGML_INCLUDE = pathlib.Path(DEFAULT_LIB).parents[2] / "ggml" / "include"
STRUCTS = {"llama_model_params": ModelParams, "llama_context_params": ContextParams,
           "llama_model_tensor_buft_override": BuftOverride}


@pytest.mark.skipif(not (shutil.which("gcc") and (INCLUDE / "llama.h").exists()), reason="needs gcc and llama.h")
def test_struct_layouts_match_llama_h(tmp_path):
    lines = ['#include <stdio.h>', '#include <stddef.h>', '#include "llama.h"', "int main(void) {"]
    for cname, struct in STRUCTS.items():
        lines.append(f'printf("{cname} size %zu\\n", sizeof(struct {cname}));')
        for field, _ in struct._fields_:
            lines.append(f'printf("{cname} {field} %zu\\n", offsetof(struct {cname}, {field}));')
    lines.append("return 0; }")
    src = tmp_path / "layout.c"
    src.write_text("\n".join(lines))
    exe = tmp_path / "layout"
    subprocess.run(["gcc", "-I", str(INCLUDE), "-I", str(GGML_INCLUDE), str(src), "-o", str(exe)], check=True)
    want = {}
    for line in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines():
        cname, field, value = line.split()
        want[cname, field] = int(value)
    for cname, struct in STRUCTS.items():
        assert ctypes.sizeof(struct) == want[cname, "size"], cname
        for field, _ in struct._fields_:
            assert getattr(struct, field).offset == want[cname, field], (cname, field)


@pytest.mark.skipif(not __import__("os").environ.get("BUDGIE2_KD_LLAMA_TEST"),
                    reason="opt-in (BUDGIE2_KD_LLAMA_TEST=1): loads the 36 GB Qwen4-35B-A3B GGUF on a GPU")
def test_llamacpp_teacher_on_english_text():
    """The llama.cpp teacher (every expert in CPU RAM, so it fits a 6 GB GPU) on the GPU test's student-tokenized
    English text: the mapped distribution sums to 1, its argmax mostly is the actual next token, the target
    log-probabilities match the top-k where the target is in it, and padding is not valid. Run with -s for numbers."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from budgie2.configuration_budgie2 import PAD_ID
    from budgie2.kd.teacher_llamacpp import DEFAULT_GGUF, LlamaCppTeacher
    from test_kd_gpu import DOCS, TOKENIZER

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    rows = [sum((tok(d).input_ids for d in DOCS[:2]), []), sum((tok(d).input_ids for d in DOCS[2:]), [])]
    ids = np.full((2, 128), PAD_ID, np.int64)
    for r, row in enumerate(rows):
        ids[r, :min(128, len(row))] = row[:128]
    teacher = LlamaCppTeacher(DEFAULT_GGUF, k=64, n_ctx=512, n_batch=512, cpu_moe=-1)
    out = {name: torch.as_tensor(x) for name, x in teacher.numpy(ids).items()}
    teacher.llama.close()
    valid = out["valid"]
    total = torch.logaddexp(torch.logsumexp(out["logp"].float(), -1), out["logp_rest"].float())
    top1 = out["ids"][..., 0].long()
    hits = (top1[:, :-1] == torch.as_tensor(ids)[:, 1:])[valid[:, :-1]].float().mean()
    pos = len(tok("The capital of France is").input_ids) - 1
    top5 = [tok.decode([int(t)]) for t in out["ids"][0, pos, :5]]
    ce = -out["target_logp"][valid].mean()
    print(f"\nllama.cpp teacher: max |log total| {total[valid].abs().max():.2e}, argmax = next token "
          f"{hits:.1%}, CE {ce:.3f} nats, top 5 after 'The capital of France is': {top5}")
    assert total[valid].abs().max() < 5e-3 and hits > 0.4 and " Paris" in top5
    assert not valid[torch.as_tensor(ids) == PAD_ID].any() and out["target_logp"][~valid].isnan().all()
    in_top = out["ids"].long() == torch.roll(torch.as_tensor(ids), -1, 1)[..., None]
    both = in_top.any(-1) & valid
    picked = (in_top * out["logp"].float()).sum(-1)
    assert torch.allclose(picked[both], out["target_logp"][both], atol=2e-2)     # fp16 top-k against fp32 target
