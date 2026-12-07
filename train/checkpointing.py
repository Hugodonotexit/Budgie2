"""Checkpoints: written in the background, kept last N (the newest few in full), resumed exactly.

A checkpoint is a directory <output_dir>/checkpoint-<step 8 digits> (step = optimizer steps completed):

    config.json, generation_config.json, the model's .py files    loads with from_pretrained(trust_remote_code=True)
    model.safetensors                                              the fp16 weights (and the rank_of buffer)
    tokenizer files                                                a copy of TrainConfig.tokenizer_dir
    trainer_state.pt                                               step, loss scale, KD state, the stage's name,
                                                                   the last growth, the optimizer's owner map
    rank<r>.pt                                                     rank r's optimizer shard (by parameter name) and
                                                                   its sampler state (pool cursors)

Every rank snapshots what it owns into CPU memory (training pauses only for that) and writes it from a thread into
checkpoint-XXXXXXXX.partial. Rank 0's thread waits for every rank's done.<r> marker, then renames the directory, so a
directory without the .partial suffix is complete; older checkpoints beyond `keep` are then removed, and of those
kept, all but the newest `keep_full` lose their rank<r>.pt files (optimizer, sampler, Engram Adam and EMA state: about
half the size). A stripped checkpoint still loads as a model and averages (average.py last), but cannot resume a run.
One write is in flight at a time; an error in a writer is raised at the next save() or at the end.
"""

import os
import re
import shutil
import threading
import time

import torch

TRAINER_STATE = "trainer_state.pt"


def checkpoint_dirs(output_dir):
    """Complete checkpoint directories of output_dir, oldest first."""
    if not os.path.isdir(output_dir):
        return []
    found = [(int(m.group(1)), os.path.join(output_dir, d)) for d in os.listdir(output_dir)
             if (m := re.fullmatch(r"checkpoint-(\d+)", d))]
    return [path for _, path in sorted(found)]


def latest(output_dir):
    dirs = checkpoint_dirs(output_dir)
    return dirs[-1] if dirs else None


def saved_blocks(path):
    """num_blocks of the model saved in checkpoint `path` (its config.json): a grown run resumes at its saved depth."""
    import json
    with open(os.path.join(path, "config.json")) as f:
        return int(json.load(f)["num_blocks"])


def load_weights(model, path):
    """model.safetensors of checkpoint `path` into `model` (strict, cast to the model's dtypes)."""
    from safetensors.torch import load_file
    sd = load_file(os.path.join(path, "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{path}: weights do not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")


def load_rank_files(path):
    """Every rank<r>.pt of checkpoint `path`, {r: dict}."""
    out = {int(m.group(1)): torch.load(os.path.join(path, f), map_location="cpu", weights_only=False)
           for f in os.listdir(path) if (m := re.fullmatch(r"rank(\d+)\.pt", f))}
    if not out:
        raise FileNotFoundError(f"{path} has no rank<r>.pt: its optimizer state was removed (only the newest "
                                "keep_full_checkpoints keep it); it holds the weights only")
    return out


def prune(output_dir, keep, keep_full):
    """Remove checkpoints beyond the newest `keep`, and the rank<r>.pt files of those beyond the newest `keep_full`."""
    dirs = checkpoint_dirs(output_dir)
    keep, keep_full = max(1, keep), max(1, keep_full)
    for stale in dirs[:-keep]:
        shutil.rmtree(stale, ignore_errors=True)
    for old in dirs[-keep:][:-keep_full]:
        for f in os.listdir(old):
            if re.fullmatch(r"rank\d+\.pt", f):
                os.remove(os.path.join(old, f))


class AsyncCheckpointer:
    def __init__(self, output_dir, rank, world, keep, tokenizer_dir, log=print, keep_full=None):
        self.output_dir, self.rank, self.world, self.keep, self.tokenizer_dir = output_dir, rank, world, keep, tokenizer_dir
        self.keep_full = keep if keep_full is None else keep_full
        self.log, self.thread, self.error = log, None, None

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        if self.error is not None:
            err, self.error = self.error, None
            raise RuntimeError("a background checkpoint write failed") from err

    def save(self, model, step, trainer_state, rank_state, barrier=None):
        """Snapshot and write in the background. trainer_state (rank 0's, small) and rank_state (this rank's optimizer
        shard + sampler state) must already be CPU copies. `barrier` (e.g. dist.barrier) runs after the partial
        directory exists, before the other ranks write into it."""
        self.wait()
        final = os.path.join(self.output_dir, f"checkpoint-{step:08d}")
        partial = final + ".partial"
        t0 = time.time()
        if self.rank == 0:
            shutil.rmtree(partial, ignore_errors=True)
            os.makedirs(partial)
            weights = {k: v.detach().to("cpu", copy=True).contiguous() for k, v in model.state_dict().items()}
            self._small_files(model, partial)
        if barrier is not None:
            barrier()
        blocked = time.time() - t0

        def write():
            try:
                t1 = time.time()
                torch.save(rank_state, os.path.join(partial, f"rank{self.rank}.pt"))
                open(os.path.join(partial, f"done.{self.rank}"), "w").close()
                if self.rank != 0:
                    return
                from safetensors.torch import save_file
                save_file(weights, os.path.join(partial, "model.safetensors"), metadata={"format": "pt"})
                torch.save(trainer_state, os.path.join(partial, TRAINER_STATE))
                shutil.copytree(self.tokenizer_dir, partial, dirs_exist_ok=True)
                while not all(os.path.exists(os.path.join(partial, f"done.{r}")) for r in range(self.world)):
                    time.sleep(0.2)
                for r in range(self.world):
                    os.remove(os.path.join(partial, f"done.{r}"))
                shutil.rmtree(final, ignore_errors=True)
                os.rename(partial, final)                                  # complete from here on
                prune(self.output_dir, self.keep, self.keep_full)
                self.log(f"saved {final} (training paused {blocked:.1f} s, written in {time.time() - t1:.1f} s)")
            except BaseException as e:                                     # re-raised by wait()
                self.error = e

        self.thread = threading.Thread(target=write, name=f"checkpoint-{step}")
        self.thread.start()
        return final

    @staticmethod
    def _small_files(model, path):
        """config.json, generation_config.json and the model's code (trust_remote_code)."""
        from transformers.dynamic_module_utils import custom_object_save
        model.config.save_pretrained(path)
        if model.can_generate() and model.generation_config is not None:
            model.generation_config.save_pretrained(path)
        if getattr(model, "_auto_class", None) is not None:
            custom_object_save(model, path, config=model.config)
