"""train/run_stage.sh with a fake torchrun: GPU locks, restart after a crash, the crash-loop limit, SIGTERM."""

import os
import pathlib
import signal
import subprocess
import time

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "train" / "run_stage.sh"


def _run(tmp_path, fake, **env):
    exe = tmp_path / "fake"
    exe.write_text("#!/usr/bin/env bash\n" + fake)
    exe.chmod(0o755)
    e = dict(os.environ, BUDGIE2_TORCHRUN=str(exe), BUDGIE2_OUTPUT_DIR=str(tmp_path / "out"), BUDGIE2_LOCK_DIR=str(tmp_path / "locks"),
             BUDGIE2_GPUS="1,2")
    e.update({"BUDGIE2_RESTART_DELAY": "0.2", **env})
    return subprocess.Popen(["bash", str(SCRIPT)], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_gives_up_after_a_crash_loop_without_progress(tmp_path):
    p = _run(tmp_path, f"echo x >> {tmp_path}/calls; exit 1\n", BUDGIE2_MAX_CRASHES="3")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 1 and len((tmp_path / "calls").read_text().split()) == 3 and "giving up" in out


def test_a_new_checkpoint_resets_the_crash_count_and_a_clean_exit_ends_the_loop(tmp_path):
    fake = (f"n=$(cat {tmp_path}/n 2>/dev/null || echo 0); echo $((n+1)) > {tmp_path}/n\n"
            f"if [ $n -lt 4 ]; then mkdir -p $BUDGIE2_OUTPUT_DIR/checkpoint-0000000$n; exit 1; fi; exit 0\n")
    p = _run(tmp_path, fake, BUDGIE2_MAX_CRASHES="2")          # four crashes, each after a new checkpoint: still no give-up
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and (tmp_path / "n").read_text().strip() == "5" and "exited cleanly" in out


def test_locked_gpu_refuses_to_start(tmp_path):
    first = _run(tmp_path, "trap 'exit 0' TERM; sleep 100 & wait\n")
    try:
        lock = tmp_path / "locks" / "budgie2-gpu1.lock"
        for _ in range(100):
            if lock.exists():
                break
            time.sleep(0.1)
        time.sleep(0.5)
        second = subprocess.run(["bash", str(SCRIPT)], env=dict(os.environ, BUDGIE2_TORCHRUN="/bin/true", BUDGIE2_GPUS="1,2",
                                BUDGIE2_OUTPUT_DIR=str(tmp_path / "out2"), BUDGIE2_LOCK_DIR=str(tmp_path / "locks")),
                                capture_output=True, text=True, timeout=30)
        assert second.returncode == 3 and "locked by another job" in second.stdout
    finally:
        first.send_signal(signal.SIGTERM)
        first.communicate(timeout=30)


def test_sigterm_in_the_restart_pause_does_not_restart(tmp_path):
    p = _run(tmp_path, f"echo x >> {tmp_path}/calls; exit 1\n", BUDGIE2_MAX_CRASHES="9", BUDGIE2_RESTART_DELAY="30")
    for _ in range(100):
        if (tmp_path / "calls").exists():
            break
        time.sleep(0.1)
    time.sleep(1.0)                                            # inside the pause
    p.send_signal(signal.SIGTERM)
    out = p.communicate(timeout=20)[0]
    assert len((tmp_path / "calls").read_text().split()) == 1 and "not restarting" in out
