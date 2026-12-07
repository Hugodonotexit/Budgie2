"""Budgie 2's trainer (docs/training.md).

    torchrun --nproc_per_node=3 train/train.py          # the stage in BUDGIE2_STAGE (default "1")

Modules:
    train_config.py   TrainConfig: every knob, and STAGES, the data-driven stage table (lengths, mixes, LR points, KD)
    data.py           the token-shard sampler (Budgie 1's shard format with uint32 ids), document starts, eval windows
    optim.py          parameter groups by name, Muon + AdamW on fp16 weights with stochastic rounding, ZeRO-1
                      sharding, the dynamic loss scaler
    fused_optim.py    fused Triton kernels of the weight update (AdamW, Muon apply and momentum + stochastic rounding)
    distill.py        the distillation hook: the KD client interface, a stub, the alpha schedule and the KD loss
    checkpointing.py  asynchronous checkpoints, keep-last-N, exact resume
    train.py          the training loop (DDP by hand: NCCL all-reduce of the fp16 gradients)
    gpu_smoke.py      GPU checks: a 2-rank DDP run of a tiny model, and the real model's memory and step time

It lives inside the repository's package (budgie2.train) so it imports the model with relative imports; the entry
points load the repository root as `budgie2` first, as tests/conftest.py does.
"""
