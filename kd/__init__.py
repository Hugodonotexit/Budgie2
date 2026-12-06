"""Distillation of a pool of Qwen3.5-tokenizer teachers into Budgie 2 (docs/distillation.md).

    teacher.py          Teacher (transformers, Qwen3.5 0.8B-9B, fp16 or LLM.int8): Budgie ids [B, T] -> the teacher's
                        next-token distributions mapped to Budgie's vocabulary, as top-k ids, log-probabilities, the
                        log of the rest, the actual next token's log-probability and a validity mask
    teacher_llamacpp.py LlamaCppTeacher: the same from a GGUF model through llama.cpp's libllama.so (Qwen4-35B-A3B)
    teacher_server.py   one server process per teacher, and the TeacherPool each training rank uses (TCP,
                        multiprocessing.connection): rows split by measured speed, prefetch, reconnect, KD on a
                        fraction of the rows; `bench`, `ce` and `ppl` commands
    cache.py            the offline teacher cache: a stage's windows scored ahead of training into resumable shards
                        (top-32, 164 bytes per token), read back by content (CachedTeacher, with live fallback)
    schedule.py         KDSchedule: alpha ramped 1 -> 0, and the stop rule (student held-out CE reaches the teacher's)
    serve_teacher.sh    the pool's server presets (second, main's 3060, third)
    make_bundle.sh      the files a teacher machine needs, without the rest of the repository

The student side is AdaptiveSoftmaxHead.kd_loss and Budgie2ForCausalLM.forward(kd_targets=..., kd_alpha=...).
Importing this package loads neither CUDA, transformers' Qwen code nor llama.cpp.
"""
