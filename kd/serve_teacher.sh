#!/usr/bin/env bash
# Starts one distillation teacher server (kd/teacher_server.py serve) with the settings of the teacher pool
# (docs/distillation.md). Run it on the teacher's machine, from the repository or from a kd/make_bundle.sh bundle:
#
#     BUDGIE2_KD_AUTHKEY=... kd/serve_teacher.sh qwen4-second     # second: Qwen4-35B-A3B via llama.cpp, V100 16 GB
#     BUDGIE2_KD_AUTHKEY=... kd/serve_teacher.sh qwen35-4b-main   # main: Qwen3.5-4B LLM.int8 on the RTX 3060 (index 0)
#     BUDGIE2_KD_AUTHKEY=... kd/serve_teacher.sh qwen35-2b-third  # third: Qwen3.5-2B fp16 on the 6 GB laptop 3060
#
# Extra arguments go to teacher_server.py (e.g. --port 7342). Environment:
#     BUDGIE2_KD_AUTHKEY   the shared secret (required; the same on every server and training rank)
#     PYTHON               the interpreter (default: python3; on third ~/evalenv/bin/python, on main ~/aienv/bin/python)
#     BUDGIE2_KD_GPU       the nvidia-smi index of the GPU (default 0)
#     BUDGIE2_KD_PORT      the port (default 7341)
#     BUDGIE2_LLAMA_LIB    libllama.so of a CUDA build of llama.cpp (qwen4-second; default the path on main)
#     BUDGIE2_KD_GGUF      first shard of the Qwen4-35B-A3B GGUF (qwen4-second; default the path on main)
#     BUDGIE2_KD_N_CPU_MOE experts of the first N layers in CPU RAM (qwen4-second; default 24, fits a 16 GB V100)
#     BUDGIE2_KD_COMMAND   serve (default), or bench: measure the teacher's tokens/s where it runs (no key needed)
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
preset=${1:?usage: $0 qwen4-second|qwen35-4b-main|qwen35-2b-third [teacher_server.py args]}
shift
command=${BUDGIE2_KD_COMMAND:-serve}
if [ "$command" = serve ] && [ -z "${BUDGIE2_KD_AUTHKEY:-}" ]; then
    echo "set BUDGIE2_KD_AUTHKEY (the same secret as on the training ranks)" >&2
    exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${BUDGIE2_KD_GPU:-0}
export HF_HUB_OFFLINE=1                        # weights come from the local Hugging Face cache, never downloaded
python=${PYTHON:-python3}
common=(--host 0.0.0.0 --port "${BUDGIE2_KD_PORT:-7341}")
case $preset in
    qwen4-second)
        # As llama-server -ngl 99 --n-cpu-moe 24 -ot per_layer_token_embd=CPU: the 22 GB Q8 per-layer token lookup
        # table and the experts of layers 0-23 stay in CPU RAM; the rest on the V100. Rows up to 4096 tokens.
        args=(--backend llamacpp --n-cpu-moe "${BUDGIE2_KD_N_CPU_MOE:-24}" --n-ctx 4096 --n-batch 2048)
        [ -n "${BUDGIE2_KD_GGUF:-}" ] && args+=(--gguf "$BUDGIE2_KD_GGUF")
        ;;
    qwen35-4b-main)
        args=(--model Qwen/Qwen3.5-4B --quantize 8bit)
        ;;
    qwen35-2b-third)
        # 6 GB: fp16 weights (4.5 GB with the tied head) leave ~1 GB, so the transformer runs 2048 tokens at a time.
        args=(--model Qwen/Qwen3.5-2B --tokens-per-forward 2048 --head-chunk 512)
        ;;
    *)
        echo "unknown preset $preset" >&2
        exit 2
        ;;
esac
exec "$python" "$here/teacher_server.py" "$command" "${args[@]}" "${common[@]}" "$@"
