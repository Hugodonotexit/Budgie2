"""Stochastic depth (Huang et al. 2016) early in training: whole decoder layers skipped at random, for speed.

At a step with drop-path level p_max (Stage.drop_path), layer i of L is skipped with probability p_max * (i + 1) / L
(deeper layers more often; the "linear decay" rule of the paper). The decision is per STEP, for every row of every
micro-batch, and comes from a generator seeded with (seed, step) alone, so every rank skips the same layers: a skipped
layer gets no gradient on any rank, and the trainer leaves it out of the all-reduce, the clipping norm and the
optimizer step for that step (its momentum and weight decay wait, as with a parameter whose .grad is None). The point
is cheaper steps: a skipped layer costs nothing forward or backward.

Never skipped: layers whose K/V a later layer reads (config.kv_share owners: the reader needs it), and every layer
while the trainer is in a post-growth freeze, at eval, or when p_max is 0.

A surviving layer's residual branches are scaled by 1 / (1 - p_i) during training (drop_path_scale, "inverted"
stochastic depth as in timm's DropPath), so the expected residual update matches the eval-time network, which runs
every layer unscaled. Skipping and scaling happen outside the layer's gradient checkpoint and compiled code (DropPath),
so a compiled layer never recompiles for them.
"""

import numpy as np


def drop_mask(seed, step, n_layers, p_max, protected=()):
    """(skipped layer indices, keep probability of every layer) at `step`; the same on every rank."""
    if p_max <= 0:
        return [], [1.0] * n_layers
    p = [p_max * (i + 1) / n_layers for i in range(n_layers)]
    for i in protected:
        p[i] = 0.0
    u = np.random.default_rng([seed, step, 9173]).random(n_layers)
    return [i for i in range(n_layers) if u[i] < p[i]], [1.0 - x for x in p]


class DropPath:
    """Installs itself on the decoder layers of `model` (a Budgie2ForCausalLM) by giving each layer a subclass of its
    own class whose __call__ does the skipping and scaling OUTSIDE the layer's gradient checkpoint and compiled code
    (so neither sees a changing Python decision); set() chooses the step's skipped layers and scales, remove() restores
    the plain classes."""

    def __init__(self, model, scale=True):
        self.layers = list(model.model.layers)
        self.scale_on = scale
        self.protected = sorted(set(model.config.kv_share.values()))
        self.skip = set()
        for i, layer in enumerate(self.layers):
            layer._drop_scale = 1.0
            layer._drop_index, layer._drop_owner = i, self
            layer.__class__ = _droppable(type(layer))

    def set(self, skipped, keep):
        self.skip = set(skipped)
        for layer, q in zip(self.layers, keep):
            layer._drop_scale = 1.0 / q if self.scale_on and q < 1 else 1.0

    def remove(self):
        for layer in self.layers:
            layer.__class__ = layer.__class__.__bases__[0]
            del layer._drop_scale, layer._drop_index, layer._drop_owner
        self.layers = []


_CLASSES = {}


def _droppable(cls):
    """cls with a __call__ that skips the layer (returning its input and no K/V) when its owner says so in training, and
    else adds the layer's residual update times its scale."""
    if cls not in _CLASSES:
        def __call__(self, x, *args, **kwargs):
            owner = self._drop_owner
            if not self.training:
                return super(sub, self).__call__(x, *args, **kwargs)
            if self._drop_index in owner.skip:
                return x, None
            y, kv = super(sub, self).__call__(x, *args, **kwargs)
            if self._drop_scale != 1.0:
                y = x + (y - x) * self._drop_scale
            return y, kv

        sub = type(f"Droppable{cls.__name__}", (cls,), {"__call__": __call__})
        _CLASSES[cls] = sub
    return _CLASSES[cls]
