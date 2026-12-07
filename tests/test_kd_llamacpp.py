"""The llama.cpp teacher (kd/teacher_llamacpp.py): its ctypes struct layouts against include/llama.h, compiled with the
C compiler (skipped without gcc or the llama.cpp checkout). The model itself is exercised on a GPU by hand
(docs/distillation.md: `teacher_server.py ppl` and `bench`), not here: it needs 36 GB of GGUF and minutes to load."""

import ctypes
import os
import pathlib
import shutil
import subprocess
import types

import pytest

from budgie2.kd import teacher_llamacpp as T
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


# ---- the Windows build of llama.cpp, checked from Linux (2026-12-08) ----


@pytest.mark.skipif(not (shutil.which("x86_64-w64-mingw32-gcc") and (INCLUDE / "llama.h").exists()), reason="needs mingw-w64 and llama.h")
def test_struct_layouts_match_llama_h_under_the_windows_abi(tmp_path):
    """Compile-time asserts (nothing is run): the 64-bit Windows data model (LLP64, MSVC-compatible layout) puts every
    field where the ctypes mirrors put it."""
    lines = ["#include <stddef.h>", "#include <stdbool.h>", '#include "llama.h"']
    for cname, struct in STRUCTS.items():
        lines.append(f'_Static_assert(sizeof(struct {cname}) == {ctypes.sizeof(struct)}, "size of {cname}");')
        for field, _ in struct._fields_:
            lines.append(f'_Static_assert(offsetof(struct {cname}, {field}) == {getattr(struct, field).offset}, "{cname}.{field}");')
    (tmp_path / "layout.c").write_text("\n".join(lines) + "\n")
    subprocess.run(["x86_64-w64-mingw32-gcc", "-c", "-I", str(INCLUDE), "-I", str(GGML_INCLUDE), str(tmp_path / "layout.c"),
                    "-o", str(tmp_path / "layout.o")], check=True)


def _fake(commit, model=None, context=None):
    return types.SimpleNamespace(commit=commit, llama_model_default_params=model, llama_context_default_params=context)


def test_check_build_refuses_other_commits_and_shifted_defaults(monkeypatch):
    monkeypatch.delenv(T.CHECK_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not 7258196"):
        T.check_build(_fake("deadbee"), "x/llama.dll")
    monkeypatch.setenv(T.CHECK_ENV, "0")
    T.check_build(_fake("deadbee"), "x/llama.dll")                     # the escape hatch
    monkeypatch.delenv(T.CHECK_ENV)
    good_m, good_c = T.ModelParams(**{**dict.fromkeys([f for f, _ in T.ModelParams._fields_], 0), **T.MODEL_DEFAULTS}), \
        T.ContextParams(**{**dict.fromkeys([f for f, _ in T.ContextParams._fields_], 0), **T.CONTEXT_DEFAULTS})
    T.check_build(_fake("7258196bf", lambda: good_m, lambda: good_c), "x/llama.dll")          # the official release
    T.check_build(_fake("unknown", lambda: good_m, lambda: good_c), "x/llama.dll")      # a source copy without git history
    T.check_build(_fake("", lambda: good_m, lambda: good_c), "x/llama.dll")
    good_m.lazy_mode = 0                                               # a field moved: a neighbour's value lands here
    with pytest.raises(RuntimeError, match="lazy_mode"):
        T.check_build(_fake("7258196bf", lambda: good_m, lambda: good_c), "x/llama.dll")


def test_ensure_backends_loads_from_the_library_folder_only_when_none_are_registered():
    class G:
        def __init__(self, n): self.n, self.path = n, None
        def ggml_backend_reg_count(self): return self.n
        def ggml_backend_load_all_from_path(self, p): self.path = p
    g = G(2); T.ensure_backends(g, "/x"); assert g.path is None
    g = G(0)
    with pytest.raises(RuntimeError, match="no ggml backend library"):
        T.ensure_backends(g, "/x")
    assert g.path == b"/x"


@pytest.mark.skipif(not os.path.exists(T.DEFAULT_LIB), reason="needs the Linux build")
def test_windows_branch_on_dll_named_copies_of_the_linux_build(tmp_path, monkeypatch):
    """The Windows code path of load_library (PATH, KMP, DLL names llama.dll / ggml.dll / ggml-base.dll) against links
    named like the release's files."""
    src = pathlib.Path(T.DEFAULT_LIB).parent
    for dll, so in (("llama.dll", "libllama.so"), ("ggml.dll", "libggml.so"), ("ggml-base.dll", "libggml-base.so")):
        os.symlink(src / so, tmp_path / dll)
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    lib = T.load_library(str(tmp_path / "llama.dll"), platform="win32")
    assert lib.commit.startswith(T.LLAMA_COMMIT) and lib.cpu_buffer_type
    assert os.environ["PATH"].split(os.pathsep)[0] == str(tmp_path) and os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
