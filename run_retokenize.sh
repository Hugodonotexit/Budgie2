#!/usr/bin/env bash
# Convert Budgie 1's corpus into Budgie 2's tokens (docs/data.md), in the background with logs, resumable:
#
#   ./run_retokenize.sh                 # stage 1's files first (then its pool is built), then everything else
#   tail -f /home/hugo/dolma_data/budgie2/logs/retokenize_*.log
#
# Rerunning it after a stop (or a crash) skips every file that is done (<file>.done.json) and redoes the rest.
# Steps, one after the other:
#   1. data/retokenize.py --stage 1       the files stage 1's pool needs (~22.8B Budgie 1 tokens) + the eval sources,
#                                         then finalize: manifest (partial categories marked), eval set, blocklist
#   2. data/pools.py --stage 1           stage 1's pool (skipped if it exists: a run may already read it)
#   3. data/verify.py --categories <stage-1 sources>   sampled documents checked against Budgie 1 (log only)
#   4. data/retokenize.py                 everything else (the rest of the text, eval_long, images, pref), finalize
#   5. data/verify.py                     every converted file, sampled (log only)
# Environment: BUDGIE2_DATA_OUT (default /home/hugo/dolma_data/budgie2), BUDGIE2_DATA_WORKERS (default 80),
# BUDGIE2_PYTHON (default /home/hugo/aienv/bin/python).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${BUDGIE2_DATA_OUT:-/home/hugo/dolma_data/budgie2}"
WORKERS="${BUDGIE2_DATA_WORKERS:-80}"
PY="${BUDGIE2_PYTHON:-/home/hugo/aienv/bin/python}"
LOGS="$OUT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="$LOGS/retokenize_$STAMP.log"
mkdir -p "$LOGS"

if [[ "${1:-}" != "--foreground" ]]; then
    nohup "$0" --foreground > "$LOG" 2>&1 &
    echo "started (pid $!), log: $LOG"
    exit 0
fi

export CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$REPO"
echo "== $(date) retokenize into $OUT with $WORKERS processes (repo $(git rev-parse --short HEAD 2>/dev/null || echo '?'))"

echo "== $(date) step 1: stage 1's files"
"$PY" data/retokenize.py --out "$OUT" --stage 1 --workers "$WORKERS"

if [[ -e "$OUT/stages/1/pool.json" ]]; then
    echo "== $(date) step 2: $OUT/stages/1 exists, kept"
else
    echo "== $(date) step 2: stage 1's pool"
    "$PY" data/pools.py --stage 1 --data "$OUT" --root "$OUT/stages" || echo "pool: FAILED (see above); conversion goes on"
fi

echo "== $(date) step 3: verify stage 1's categories"
STAGE1_CATS="$("$PY" data/stages.py --stage 1 --sources)"
"$PY" data/verify.py --out "$OUT" --trees text --categories "$STAGE1_CATS" --docs 20 --workers 32 || echo "verify: PROBLEMS (see above)"

echo "== $(date) step 4: everything else"
"$PY" data/retokenize.py --out "$OUT" --workers "$WORKERS"

echo "== $(date) step 5: verify everything"
"$PY" data/verify.py --out "$OUT" --docs 20 --workers 32 || echo "verify: PROBLEMS (see above)"
echo "== $(date) done"
