#!/usr/bin/env bash
# Copies what a teacher server needs into DIR, in the repository's layout, so a teacher machine can run
#     python DIR/kd/teacher_server.py serve ...
# without the rest of Budgie 2 (its kernels, fla, the model): kd/*.py and serve_teacher.sh, vocab_map.py,
# configuration_budgie2.py (transformers' PretrainedConfig only) and the two distillation maps in tokenizer/ (~2 MB).
# The machine needs Python with numpy, torch and transformers (or, for the llama.cpp backend, numpy, torch and a
# llama.cpp build).
#
#     kd/make_bundle.sh /tmp/kd-bundle && rsync -a /tmp/kd-bundle/ third:budgie2-kd/
set -euo pipefail
if [ $# -ne 1 ]; then
    echo "usage: $0 DIR" >&2
    exit 2
fi
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dir=$1
mkdir -p "$dir/kd" "$dir/tokenizer"
cp "$root"/kd/*.py "$root"/kd/serve_teacher.sh "$dir/kd/"
cp "$root/vocab_map.py" "$root/configuration_budgie2.py" "$dir/"
cp "$root/kd/windows/start_teacher.bat" "$dir/"                 # the Windows PC's launcher (CRLF, kept as is)
chmod +x "$dir/start_teacher.bat"      # Samba refuses to let Windows run a share file without the execute bit
cp "$root/tokenizer/student_to_qwen.npy" "$root/tokenizer/qwen_to_student.npy" "$dir/tokenizer/"
echo "teacher bundle in $dir ($(du -sh "$dir" | cut -f1))"
