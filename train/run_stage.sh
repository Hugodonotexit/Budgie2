#!/usr/bin/env bash
# Run one stage of the trainer on the three V100s and keep it running: the launcher for a multi-day run.
#
#     nohup train/run_stage.sh > /dev/null 2>&1 &          # stage BUDGIE2_STAGE (default 1)
#     kill -TERM <pid of this script>                        # checkpoint at the next step boundary, then stop for good
#
# What it does that a bare `torchrun` does not:
#   * holds the GPU locks (flock /tmp/claude-1000/budgie2-gpu<N>.lock, ascending order) for the whole run, so nothing else
#     starts on the cards (a second process on a 16 GB card makes the 10-block step run out of memory, docs/training.md);
#   * gives torchrun a 30-minute shutdown timeout: its default is 30 SECONDS, after which it SIGKILLs the workers, and a
#     step at 10 blocks x 4,096 tokens takes 46 s plus the checkpoint write, so a plain `kill -TERM torchrun` would lose
#     the graceful stop (the trainer's SIGTERM handler checkpoints at the next step boundary, every rank together);
#   * restarts after a crash (the trainer resumes from the newest complete checkpoint by itself), at most MAX_CRASHES in a row
#     without a new checkpoint in between (a crash loop at the same step stops here instead of burning days), 60 s apart;
#   * logs to <output dir>/console.log (appended); the trainer's own train.log / metrics.jsonl are in the same directory.
# A clean exit of the trainer (stage finished, or a SIGTERM stop) ends the loop.
#
# Environment: BUDGIE2_STAGE, BUDGIE2_OUTPUT_DIR, BUDGIE2_DATA_DIR, BUDGIE2_TRAIN_OVERRIDES (docs/training.md: distillation is off in the
# stage table, so pass {"stage.kd.enabled": true, "stage.kd.addresses": [...]} and export BUDGIE2_KD_AUTHKEY), plus
#   BUDGIE2_GPUS (default "1,2,3": nvidia-smi indices in PCI order; the RTX 3060 at index 0 holds the 4B teacher: never use it),
#   BUDGIE2_PYTHON_BIN (default /home/hugo/aienv/bin), BUDGIE2_LOCK_DIR (default /tmp/claude-1000),
#   BUDGIE2_LOCK_WAIT (1: wait for a GPU lock held by another job instead of exiting with status 3),
#   BUDGIE2_MAX_CRASHES (default 3), BUDGIE2_RESTART_DELAY (seconds between a crash and the restart, default 60), BUDGIE2_TORCHRUN (default $BUDGIE2_PYTHON_BIN/torchrun; tests put a fake here).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${BUDGIE2_STAGE:-1}"
OUT="${BUDGIE2_OUTPUT_DIR:-/home/hugo/ai/budgie2-stage${STAGE}}"
GPUS="${BUDGIE2_GPUS:-1,2,3}"
BIN="${BUDGIE2_PYTHON_BIN:-/home/hugo/aienv/bin}"
LOCKS="${BUDGIE2_LOCK_DIR:-/tmp/claude-1000}"
MAX_CRASHES="${BUDGIE2_MAX_CRASHES:-3}"
TORCHRUN="${BUDGIE2_TORCHRUN:-$BIN/torchrun}"

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPUS" BUDGIE2_STAGE="$STAGE" BUDGIE2_OUTPUT_DIR="$OUT"
export TORCH_ELASTIC_SHUTDOWN_TIMEOUT=1800
mkdir -p "$OUT" "$LOCKS"
log() { echo "$(date '+%F %T') run_stage: $*" | tee -a "$OUT/console.log"; }

IFS=',' read -ra CARDS <<< "$GPUS"
for g in $(printf '%s\n' "${CARDS[@]}" | sort -n); do          # ascending order, as every GPU job here
    exec {fd}>"$LOCKS/budgie2-gpu${g}.lock"
    if [ "${BUDGIE2_LOCK_WAIT:-0}" = 1 ]; then
        log "waiting for GPU $g (flock $LOCKS/budgie2-gpu${g}.lock)"; flock "$fd"
    elif ! flock -n "$fd"; then log "GPU $g is locked by another job (flock $LOCKS/budgie2-gpu${g}.lock): not starting"; exit 3; fi
done

newest() { ls -d "$OUT"/checkpoint-[0-9]* 2>/dev/null | grep -v '\.partial$' | sort | tail -1; }

PID=""
trap 'log "SIGTERM: forwarding to torchrun (checkpoint at the next step boundary)"; STOP=1; [ -n "$PID" ] && kill -TERM "$PID" 2>/dev/null' TERM INT
STOP=0
crashes=0
while true; do
    before="$(newest)"
    log "starting stage $STAGE on GPUs $GPUS (newest checkpoint: ${before:-none}, crashes in a row: $crashes)"
    "$TORCHRUN" --nproc_per_node="${#CARDS[@]}" --shutdown-timeout 1800 "$HERE/train.py" >> "$OUT/console.log" 2>&1 &
    PID=$!
    wait "$PID"; code=$?
    # a trapped signal interrupts the first wait: wait again for the real exit status
    while kill -0 "$PID" 2>/dev/null; do wait "$PID"; code=$?; done
    PID=""
    if [ "$code" -eq 0 ]; then log "trainer exited cleanly (stage finished or stopped by SIGTERM)"; exit 0; fi
    if [ "$STOP" -eq 1 ]; then log "stopped by SIGTERM, exit status $code"; exit "$code"; fi
    after="$(newest)"
    if [ "$after" != "$before" ]; then crashes=1; else crashes=$((crashes + 1)); fi
    log "trainer failed with exit status $code (newest checkpoint: ${after:-none})"
    if [ "$crashes" -ge "$MAX_CRASHES" ]; then log "$crashes crashes in a row without a new checkpoint: giving up"; exit "$code"; fi
    sleep "${BUDGIE2_RESTART_DELAY:-60}" & SLEEPER=$!         # (a trapped signal interrupts wait at once, not a foreground sleep)
    wait "$SLEEPER"; kill "$SLEEPER" 2>/dev/null
    # a SIGTERM during the pause must not start another run
    if [ "$STOP" -eq 1 ]; then log "SIGTERM during the restart pause: not restarting"; exit "$code"; fi
done
