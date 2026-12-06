"""A llama.cpp teacher: any GGUF model with Qwen3.5's tokenizer (Qwen4-35B-A3B, which transformers cannot run), loaded
through ctypes from llama.cpp's libllama.so, giving the same results as kd/teacher.py's Teacher.

    teacher = LlamaCppTeacher(DEFAULT_GGUF, cpu_moe=24)      # experts of layers 0-23 in CPU RAM (a 16 GB V100)
    out = teacher.numpy(student_ids)                         # [B, T] Budgie ids -> the dict Teacher.numpy returns

Each row is evaluated as one sequence (memory cleared first), n_batch positions per llama.cpp call with the logits of
every position; each call's [n, n_vocab] fp32 logits are copied to `map_device` and mapped onto Budgie's vocabulary
with VocabMaps.topk_student (exact logsumexp over each Budgie token's group of Qwen tokens), map_chunk positions at
a time. Qwen4's tokenizer is Qwen3.5's plus 7 audio/TTS ids (248070-248076); those, like the LM head's padded rows,
map to no Budgie token, and their (on text, negligible) mass is renormalized away like the padded rows'.

The struct layouts and signatures mirror include/llama.h of /home/hugo/llama.cpp-upstream (2026-12, the
llama_batch_ext / llama_process API); tests/test_kd_llamacpp.py checks the layouts against the header with the C
compiler, so a llama.cpp update that changes them fails there and not with a corrupted call.

perplexity() reproduces llama-perplexity's number (chunks of n_ctx tokens, a BOS in front if the model adds one, only
the second half of each chunk scored) through the same evaluation path, to check the wrapper against the tool.
"""

import ctypes
import os
import time

import numpy as np
import torch

from ..vocab_map import load_maps
from .teacher import finish

DEFAULT_LIB = "/home/hugo/llama.cpp-upstream/build-cuda/bin/libllama.so"
LIB_ENV = "BUDGIE2_LLAMA_LIB"
DEFAULT_GGUF = "/home/hugo/models/qwen4-35b-a3b/q8ple/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
# common.h LLM_FFN_EXPS_REGEX: a MoE layer's expert tensors ("--cpu-moe" without a layer prefix, "--n-cpu-moe N" with
# blk.0 ... blk.N-1).
EXPERTS_REGEX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"
PROCESS_DECODE = 1                    # enum llama_process_type
N_POS = 4                             # GGML_MROPE_SECTIONS: positions per entry for M-RoPE models (text uses the first)
LOG_WARN = 3                          # enum ggml_log_level

c_bool, c_int, c_i32, c_u32, c_float, c_size, c_ptr = (ctypes.c_bool, ctypes.c_int, ctypes.c_int32, ctypes.c_uint32,
                                                       ctypes.c_float, ctypes.c_size_t, ctypes.c_void_p)


class ModelParams(ctypes.Structure):
    """struct llama_model_params."""
    _fields_ = [("devices", c_ptr), ("tensor_buft_overrides", c_ptr), ("n_gpu_layers", c_i32), ("split_mode", c_int),
                ("load_mode", c_int), ("lazy_mode", c_int), ("main_gpu", c_i32), ("tensor_split", c_ptr),
                ("progress_callback", c_ptr), ("progress_callback_user_data", c_ptr), ("kv_overrides", c_ptr),
                ("vocab_only", c_bool), ("check_tensors", c_bool), ("use_extra_bufts", c_bool), ("no_host", c_bool),
                ("no_alloc", c_bool), ("load_mtp", c_bool)]


class ContextParams(ctypes.Structure):
    """struct llama_context_params."""
    _fields_ = [("n_ctx", c_u32), ("n_batch", c_u32), ("n_ubatch", c_u32), ("n_seq_max", c_u32), ("n_rs_seq", c_u32),
                ("n_outputs_max", c_u32), ("n_outputs_max_per_seq", c_u32), ("n_threads", c_i32),
                ("n_threads_batch", c_i32), ("ctx_type", c_int), ("rope_scaling_type", c_int), ("pooling_type", c_int),
                ("attention_type", c_int), ("flash_attn_type", c_int), ("rope_freq_base", c_float),
                ("rope_freq_scale", c_float), ("yarn_ext_factor", c_float), ("yarn_attn_factor", c_float),
                ("yarn_beta_fast", c_float), ("yarn_beta_slow", c_float), ("yarn_orig_ctx", c_u32), ("cb_eval", c_ptr),
                ("cb_eval_user_data", c_ptr), ("type_k", c_int), ("type_v", c_int), ("moe_cache_size", c_size),
                ("moe_cache_cpu_share", c_float), ("abort_callback", c_ptr), ("abort_callback_data", c_ptr),
                ("embeddings", c_bool), ("offload_kqv", c_bool), ("no_perf", c_bool), ("op_offload", c_bool),
                ("swa_full", c_bool), ("kv_unified", c_bool), ("samplers", c_ptr), ("n_samplers", c_size),
                ("ctx_other", c_ptr)]


class BuftOverride(ctypes.Structure):
    """struct llama_model_tensor_buft_override: tensors whose name matches `pattern` (std::regex_search) go to `buft`."""
    _fields_ = [("pattern", ctypes.c_char_p), ("buft", c_ptr)]


LOG_CALLBACK = ctypes.CFUNCTYPE(None, c_int, ctypes.c_char_p, c_ptr)

# name: (result type, argument types)
SIGNATURES = {
    "llama_backend_init": (None, []),
    "llama_log_set": (None, [LOG_CALLBACK, c_ptr]),
    "llama_model_default_params": (ModelParams, []),
    "llama_context_default_params": (ContextParams, []),
    "llama_model_load_from_file": (c_ptr, [ctypes.c_char_p, ModelParams]),
    "llama_init_from_model": (c_ptr, [c_ptr, ContextParams]),
    "llama_model_free": (None, [c_ptr]),
    "llama_free": (None, [c_ptr]),
    "llama_model_get_vocab": (c_ptr, [c_ptr]),
    "llama_vocab_n_tokens": (c_i32, [c_ptr]),
    "llama_vocab_get_add_bos": (c_bool, [c_ptr]),
    "llama_vocab_bos": (c_i32, [c_ptr]),
    "llama_tokenize": (c_i32, [c_ptr, ctypes.c_char_p, c_i32, ctypes.POINTER(c_i32), c_i32, c_bool, c_bool]),
    "llama_n_ctx": (c_u32, [c_ptr]),
    "llama_n_batch": (c_u32, [c_ptr]),
    "llama_get_memory": (c_ptr, [c_ptr]),
    "llama_memory_clear": (None, [c_ptr, c_bool]),
    "llama_batch_ext_init": (c_ptr, [c_ptr]),
    "llama_batch_ext_free": (None, [c_ptr]),
    "llama_batch_ext_clear": (None, [c_ptr]),
    "llama_batch_ext_add_token": (c_i32, [c_ptr, c_i32, c_i32]),
    "llama_batch_ext_set_pos": (c_bool, [c_ptr, c_i32, ctypes.POINTER(c_i32)]),
    "llama_batch_ext_set_output_logits": (c_bool, [c_ptr, c_i32, c_bool]),
    "llama_process": (c_i32, [c_ptr, c_int, c_ptr]),
    "llama_get_logits": (ctypes.POINTER(c_float), [c_ptr]),
}


def load_library(path=None):
    """libllama.so with the signatures above, and ggml_backend_cpu_buffer_type from libggml-cpu.so next to it."""
    path = path or os.environ.get(LIB_ENV) or DEFAULT_LIB
    lib = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    for name, (res, args) in SIGNATURES.items():
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = res, args
    cpu = ctypes.CDLL(os.path.join(os.path.dirname(path), "libggml-cpu.so"), mode=ctypes.RTLD_GLOBAL)
    cpu.ggml_backend_cpu_buffer_type.restype, cpu.ggml_backend_cpu_buffer_type.argtypes = c_ptr, []
    lib.cpu_buffer_type = cpu.ggml_backend_cpu_buffer_type()
    return lib


@LOG_CALLBACK
def _quiet_log(level, text, user):
    """llama.cpp's log, warnings and errors only (it prints a line per tensor at load otherwise)."""
    if level >= LOG_WARN and text:
        print(text.decode(errors="replace"), end="", flush=True)


class LlamaCpp:
    """A GGUF model and one llama.cpp context for evaluating token sequences with the logits of every position.

    gguf: the model file (for a split model, the first shard; llama.cpp finds the others). n_ctx: the longest
    sequence; n_batch: positions per llama.cpp call, whose logits [n_batch, n_vocab] fp32 llama.cpp keeps in host
    memory (1 GB at 1024 for Qwen's vocabulary). n_gpu_layers: as -ngl (default all). cpu_moe: as --n-cpu-moe N (the
    expert tensors of layers 0 .. N-1 stay in CPU RAM; -1 = every layer, as --cpu-moe). cpu_tensors: more regexes of
    tensors kept in CPU RAM, as -ot <regex>=CPU (default the Q8 per-layer token-embedding lookup table of the Qwen4
    GGUF, 22 GB). n_threads: CPU threads (default min(32, cores)). flash_attn: -1 auto, 0 off, 1 on."""

    def __init__(self, gguf, lib=None, n_ctx=4096, n_batch=1024, n_ubatch=512, n_gpu_layers=-1, cpu_moe=0,
                 cpu_tensors=("per_layer_token_embd",), n_threads=None, flash_attn=-1, verbose=False):
        if not os.path.exists(gguf):
            raise FileNotFoundError(gguf)
        self.lib = lib = load_library(lib)
        if not verbose:
            lib.llama_log_set(_quiet_log, None)
        lib.llama_backend_init()
        patterns = list(cpu_tensors)
        if cpu_moe < 0:
            patterns.append(EXPERTS_REGEX)
        else:
            patterns += [rf"blk\.{i}{EXPERTS_REGEX}" for i in range(cpu_moe)]
        # The override array (NULL-terminated) and its strings must stay alive as long as the model.
        self._overrides = (BuftOverride * (len(patterns) + 1))(
            *[BuftOverride(p.encode(), lib.cpu_buffer_type) for p in patterns], BuftOverride(None, None))
        mp = lib.llama_model_default_params()
        mp.n_gpu_layers = n_gpu_layers
        mp.tensor_buft_overrides = ctypes.cast(self._overrides, c_ptr) if patterns else None
        self.model = lib.llama_model_load_from_file(gguf.encode(), mp)
        if not self.model:
            raise RuntimeError(f"llama.cpp could not load {gguf}")
        cp = lib.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch = n_ctx, n_batch, min(n_ubatch, n_batch)
        cp.n_seq_max, cp.n_outputs_max, cp.n_outputs_max_per_seq = 1, 0, 0     # every position's logits
        cp.n_threads = cp.n_threads_batch = n_threads or min(32, os.cpu_count())
        cp.flash_attn_type = flash_attn
        self.ctx = lib.llama_init_from_model(self.model, cp)
        if not self.ctx:
            lib.llama_model_free(self.model)
            raise RuntimeError("llama.cpp could not create a context (n_ctx / n_batch too large for the GPU?)")
        self.vocab = lib.llama_model_get_vocab(self.model)
        self.n_vocab = lib.llama_vocab_n_tokens(self.vocab)
        self.n_ctx, self.n_batch = lib.llama_n_ctx(self.ctx), lib.llama_n_batch(self.ctx)
        self.batch = lib.llama_batch_ext_init(self.ctx)
        self._pos = (c_i32 * N_POS)()

    def tokenize(self, text, add_special=True):
        """llama.cpp's tokenization of text (bytes or str) as an int32 array (as common_tokenize: no special-token
        parsing)."""
        data = text.encode() if isinstance(text, str) else text
        cap = len(data) + 16
        out = (c_i32 * cap)()
        n = self.lib.llama_tokenize(self.vocab, data, len(data), out, cap, add_special, False)
        if n < 0:
            raise RuntimeError(f"llama_tokenize failed ({n})")
        return np.ctypeslib.as_array(out)[:n].copy()

    def logits(self, tokens, first=0):
        """Evaluates the token sequence from position 0 (as a fresh sequence) and yields (start, logits) for every
        call, logits [n, n_vocab] fp32 of positions start .. start + n - 1 counted from `first`: positions before
        `first` are evaluated but give no logits. The array is llama.cpp's buffer, valid only until the next call."""
        lib, tokens = self.lib, np.asarray(tokens)
        if len(tokens) > self.n_ctx:
            raise ValueError(f"{len(tokens)} tokens do not fit the context of {self.n_ctx} (raise n_ctx)")
        lib.llama_memory_clear(lib.llama_get_memory(self.ctx), True)
        for start in range(0, len(tokens), self.n_batch):
            lib.llama_batch_ext_clear(self.batch)
            stop = min(start + self.n_batch, len(tokens))
            n_out = 0
            for j in range(start, stop):
                idx = lib.llama_batch_ext_add_token(self.batch, 0, int(tokens[j]))
                if idx < 0:
                    raise RuntimeError(f"llama_batch_ext_add_token failed ({idx}) for token {int(tokens[j])}")
                self._pos[0] = j
                lib.llama_batch_ext_set_pos(self.batch, idx, self._pos)
                if j >= first:
                    lib.llama_batch_ext_set_output_logits(self.batch, idx, True)
                    n_out += 1
            ret = lib.llama_process(self.ctx, PROCESS_DECODE, self.batch)
            if ret != 0:
                raise RuntimeError(f"llama_process failed ({ret})")
            if n_out:
                ptr = lib.llama_get_logits(self.ctx)
                yield max(start, first), np.ctypeslib.as_array(ptr, shape=(n_out, self.n_vocab))

    def close(self):
        if self.ctx:
            self.lib.llama_batch_ext_free(self.batch)
            self.lib.llama_free(self.ctx)
            self.lib.llama_model_free(self.model)
            self.ctx = self.model = None


class LlamaCppTeacher:
    """The kd/teacher.py interface over a LlamaCpp model: numpy(student_ids [B, T]) -> {"ids" int32 [B, T, k], "logp"
    fp16, "logp_rest" fp16 [B, T], "target_logp" fp32 [B, T], "valid" bool [B, T]}, position t holding the
    distribution of token t + 1.

    map_device: the torch device of the vocabulary mapping (default cuda:0 when there is a GPU: a few hundred MB next
    to llama.cpp's own use); map_chunk: positions mapped at a time. Other arguments go to LlamaCpp."""

    def __init__(self, gguf=DEFAULT_GGUF, k=64, map_device=None, map_chunk=256, maps=None, **llama_kwargs):
        self.llama = LlamaCpp(gguf, **llama_kwargs)
        self.k, self.map_chunk = int(k), int(map_chunk)
        self.map_device = torch.device(map_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.maps = maps or load_maps()
        if self.llama.n_vocab > self.maps.qwen_rows:
            raise ValueError(f"{gguf} has {self.llama.n_vocab} tokens; the maps cover {self.maps.qwen_rows}")
        self.name = os.path.basename(gguf).split("-0000")[0].removesuffix(".gguf")

    def __call__(self, student_ids):
        """Budgie ids [B, T] -> the dict of torch tensors on map_device (as Teacher.__call__)."""
        ids = torch.as_tensor(np.asarray(student_ids), dtype=torch.long)
        if ids.dim() != 2:
            raise ValueError(f"student ids must be [B, T], got {tuple(ids.shape)}")
        qwen, mask = self.maps.teacher_input_ids(ids)
        B, T = ids.shape
        dev, k = self.map_device, self.k
        out = {"ids": torch.empty(B, T, k, dtype=torch.int32, device=dev),
               "logp": torch.empty(B, T, k, dtype=torch.float16, device=dev),
               "logp_rest": torch.empty(B, T, dtype=torch.float16, device=dev),
               "target_logp": torch.empty(B, T, dtype=torch.float32, device=dev)}
        targets = torch.roll(ids, -1, 1).to(dev)              # token t + 1 (the last position's is junk: not valid)
        with torch.no_grad():
            for r in range(B):
                for start, logits in self.llama.logits(qwen[r].numpy()):
                    for s in range(0, len(logits), self.map_chunk):
                        chunk = torch.from_numpy(logits[s:s + self.map_chunk]).to(dev)
                        at = slice(start + s, start + s + len(chunk))
                        top, logp, rest, target = self.maps.topk_student(chunk, k, targets[r, at])
                        out["ids"][r, at], out["logp"][r, at], out["logp_rest"][r, at] = top, logp, rest
                        out["target_logp"][r, at] = target
        return finish({name: x.flatten(0, 1) for name, x in out.items()}, ids, mask)

    def numpy(self, student_ids):
        """__call__ with numpy arrays on the host (what the server sends)."""
        return {name: x.cpu().numpy() for name, x in self(student_ids).items()}


def perplexity(llama, text, n_ctx):
    """llama-perplexity's PPL of `text` with chunks of n_ctx tokens (its default mode): the text is tokenized as it
    does (special tokens added), cut into whole chunks, each chunk's first token replaced by BOS when the model adds
    one, and the next-token NLL of positions n_ctx / 2 .. n_ctx - 2 of each chunk averaged. Returns (PPL, scored
    tokens, seconds per chunk)."""
    tokens = llama.tokenize(text, add_special=True)
    add_bos = llama.lib.llama_vocab_get_add_bos(llama.vocab)
    bos = llama.lib.llama_vocab_bos(llama.vocab)
    n_chunk = len(tokens) // n_ctx
    if n_chunk < 1:
        raise ValueError(f"the text has {len(tokens)} tokens, fewer than one chunk of {n_ctx}")
    first, nll, count = n_ctx // 2, 0.0, 0
    t = time.perf_counter()
    for i in range(n_chunk):
        chunk = tokens[i * n_ctx:(i + 1) * n_ctx].copy()
        if add_bos:
            chunk[0] = bos
        for start, logits in llama.logits(chunk, first=first):
            lp = torch.log_softmax(torch.from_numpy(logits).double(), -1)
            pos = np.arange(start, start + len(logits))
            keep = pos < n_ctx - 1                       # the last position's target is outside the chunk
            target = torch.from_numpy(chunk[pos[keep] + 1].astype(np.int64))
            nll -= lp[torch.from_numpy(np.nonzero(keep)[0]), target].sum().item()
            count += int(keep.sum())
    seconds = (time.perf_counter() - t) / n_chunk
    return float(np.exp(nll / count)), count, seconds
