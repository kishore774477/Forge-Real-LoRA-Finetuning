"""LoRA (Hu et al., 2021) on top of the base model.

A frozen projection y = xW + b becomes

    y = xW + b + (alpha / r) * (x A) B

with A of shape (d_in, r) drawn from a Gaussian and B of shape
(r, d_out) set to zero. Because B starts at zero, the wrapped model is
*exactly* the base model before the first update; only A and B are
handed to the optimizer, so W and b never change; and after training
the low-rank update can be folded back in, W' = W + (alpha/r) A B,
giving a plain model with zero inference overhead. All three of those
properties are tests in this repo, not claims.
"""
import numpy as np

from .autodiff import Tensor
from .model import Linear

ATTENTION = ("q", "k", "v", "o")
ALL_PROJECTIONS = ("q", "k", "v", "o", "fc1", "fc2")
DEFAULT_TARGETS = ATTENTION  # see README: attention-only adapters transferred best


class LoRALinear:
    def __init__(self, base, r, alpha, rng):
        d_in, d_out = base.W.shape
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r
        self.A = Tensor(rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, r)))
        self.B = Tensor(np.zeros((r, d_out)))

    def __call__(self, x):
        return self.base(x) + ((x @ self.A) @ self.B) * self.scale

    def delta_W(self):
        return self.scale * (self.A.data @ self.B.data)

    def merged(self):
        lin = Linear.__new__(Linear)
        lin.W = Tensor(self.base.W.data + self.delta_W())
        lin.b = Tensor(self.base.b.data.copy())
        return lin


def apply_lora(model, r=4, alpha=8.0, targets=DEFAULT_TARGETS, seed=0):
    """Wrap the chosen projections in place; return {name: LoRALinear}."""
    rng = np.random.default_rng(1000 + seed)
    adapters = {}
    for name, parent, attr in model.linears():
        if attr in targets:
            wrapped = LoRALinear(getattr(parent, attr), r, alpha, rng)
            setattr(parent, attr, wrapped)
            adapters[name] = wrapped
    return adapters


def adapter_parameters(adapters):
    out = []
    for a in adapters.values():
        out += [a.A, a.B]
    return out


def n_adapter_params(adapters):
    return sum(p.data.size for p in adapter_parameters(adapters))


def merge_lora(model):
    """Fold every adapter into its base weight, in place, and unwrap it."""
    for _, parent, attr in model.linears():
        lin = getattr(parent, attr)
        if isinstance(lin, LoRALinear):
            setattr(parent, attr, lin.merged())


def adapter_state(adapters):
    sd = {}
    for name, a in adapters.items():
        sd[name + ".A"] = a.A.data.copy()
        sd[name + ".B"] = a.B.data.copy()
    return sd


def delta_spectrum(adapter):
    """Singular values of the learned update (alpha/r)AB: at most r of
    them can be non-zero, which is the whole point of low rank."""
    return np.linalg.svd(adapter.delta_W(), compute_uv=False)
