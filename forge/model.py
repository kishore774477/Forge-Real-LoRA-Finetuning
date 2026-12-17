"""The base model: the same tiny decoder-only transformer as Day 36
(Atom), slightly wider, with named parameters so it can be saved to and
loaded from a checkpoint. Every projection is a `Linear` held as a named
attribute, which is what lets `forge.lora` swap individual projections
for LoRA-wrapped versions without touching the rest of the network.
"""
import math

import numpy as np

from .autodiff import Tensor, embedding_lookup


def _param(rng, *shape, scale=None):
    if scale is None:
        scale = 1.0 / math.sqrt(shape[0])
    return Tensor(rng.normal(0.0, scale, size=shape))


def sinusoidal_positions(context_len, d_model):
    pos = np.arange(context_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000.0, (2 * (i // 2)) / d_model)
    pe = np.zeros((context_len, d_model))
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


def causal_mask_bias(seq_len):
    return np.triu(np.ones((seq_len, seq_len)), k=1) * -1e9


class Linear:
    def __init__(self, rng, d_in, d_out):
        self.W = _param(rng, d_in, d_out)
        self.b = Tensor(np.zeros(d_out))

    def __call__(self, x):
        return x @ self.W + self.b

    def named_parameters(self, prefix):
        return [(prefix + ".W", self.W), (prefix + ".b", self.b)]


class LayerNorm:
    def __init__(self, d, eps=1e-5):
        self.gamma = Tensor(np.ones(d))
        self.beta = Tensor(np.zeros(d))
        self.eps = eps

    def __call__(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        var = (centered * centered).mean(axis=-1, keepdims=True)
        return centered / (var + self.eps).sqrt() * self.gamma + self.beta

    def named_parameters(self, prefix):
        return [(prefix + ".gamma", self.gamma), (prefix + ".beta", self.beta)]


class CausalSelfAttention:
    def __init__(self, rng, d_model, n_heads):
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.q = Linear(rng, d_model, d_model)
        self.k = Linear(rng, d_model, d_model)
        self.v = Linear(rng, d_model, d_model)
        self.o = Linear(rng, d_model, d_model)

    def _split(self, x, B, S):
        return x.reshape(B, S, self.n_heads, self.d_head).permute(0, 2, 1, 3)

    def __call__(self, x):
        B, S, D = x.shape
        q = self._split(self.q(x), B, S)
        k = self._split(self.k(x), B, S)
        v = self._split(self.v(x), B, S)
        scores = (q @ k.swap_last()) * (1.0 / math.sqrt(self.d_head))
        scores = scores + Tensor(causal_mask_bias(S), requires_grad=False)
        out = (scores.softmax(axis=-1) @ v).permute(0, 2, 1, 3).reshape(B, S, D)
        return self.o(out)


class FeedForward:
    def __init__(self, rng, d_model, d_ff):
        self.fc1 = Linear(rng, d_model, d_ff)
        self.fc2 = Linear(rng, d_ff, d_model)

    def __call__(self, x):
        return self.fc2(self.fc1(x).relu())


class Block:
    def __init__(self, rng, d_model, n_heads, d_ff):
        self.ln1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(rng, d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ff = FeedForward(rng, d_model, d_ff)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ff(self.ln2(x))


LINEAR_SLOTS = [("attn", "q"), ("attn", "k"), ("attn", "v"), ("attn", "o"), ("ff", "fc1"), ("ff", "fc2")]


class TinyLM:
    def __init__(self, vocab_size, context_len=16, d_model=48, n_heads=4, n_layers=2, d_ff=96, seed=0):
        rng = np.random.default_rng(seed)
        self.config = dict(vocab_size=vocab_size, context_len=context_len, d_model=d_model,
                           n_heads=n_heads, n_layers=n_layers, d_ff=d_ff)
        self.context_len = context_len
        self.tok_emb = _param(rng, vocab_size, d_model, scale=0.1)
        self.pos = sinusoidal_positions(context_len, d_model)
        self.blocks = [Block(rng, d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model)
        self.head = Linear(rng, d_model, vocab_size)

    def __call__(self, idx):
        idx = np.asarray(idx)
        _, S = idx.shape
        x = embedding_lookup(self.tok_emb, idx) + Tensor(self.pos[:S], requires_grad=False)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def linears(self):
        """(name, parent_module, attribute) for every projection inside the blocks."""
        out = []
        for i, block in enumerate(self.blocks):
            for mod_name, attr in LINEAR_SLOTS:
                parent = getattr(block, mod_name)
                out.append((f"blocks.{i}.{mod_name}.{attr}", parent, attr))
        return out

    def named_parameters(self):
        """The *base* parameters only (a LoRA wrapper reports its frozen
        base Linear here, and its own A/B through forge.lora)."""
        params = [("tok_emb", self.tok_emb)]
        for i, block in enumerate(self.blocks):
            params += block.ln1.named_parameters(f"blocks.{i}.ln1")
            params += block.ln2.named_parameters(f"blocks.{i}.ln2")
        for name, parent, attr in self.linears():
            lin = getattr(parent, attr)
            lin = getattr(lin, "base", lin)
            params += lin.named_parameters(name)
        params += self.ln_f.named_parameters("ln_f")
        params += self.head.named_parameters("head")
        return params

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def n_params(self):
        return sum(p.data.size for p in self.parameters())

    def state_dict(self):
        return {n: p.data.copy() for n, p in self.named_parameters()}

    def load_state_dict(self, sd):
        for n, p in self.named_parameters():
            if sd[n].shape != p.data.shape:
                raise ValueError(f"shape mismatch for {n}: {sd[n].shape} vs {p.data.shape}")
            p.data = sd[n].astype(np.float64).copy()
            p.grad = np.zeros_like(p.data)

    def generate(self, idx, n_new, stop_ids=()):
        idx = list(idx)
        for _ in range(n_new):
            logits = self([idx[-self.context_len:]]).data[0, -1]
            nxt = int(np.argmax(logits))
            idx.append(nxt)
            if nxt in stop_ids:
                break
        return idx


class Adam:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.99), eps=1e-8):
        self.params = params
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self):
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * p.grad
            v *= self.b2
            v += (1 - self.b2) * p.grad ** 2
            m_hat = m / (1 - self.b1 ** self.t)
            v_hat = v / (1 - self.b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
