"""Pretrain the base model on the plain-sentence corpus and save it.

The checkpoint ships in forge/checkpoints/base.npz so the dashboard
starts instantly; `python -m forge.pretrain` regenerates it (same seed,
same result) in about two minutes on a CPU.
"""
import json
import time
from pathlib import Path

import numpy as np

from .autodiff import cross_entropy
from .data import build_pretrain_corpus, get_lm_batch, make_tokenizer
from .model import Adam, TinyLM

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
BASE_PATH = CKPT_DIR / "base.npz"
PRETRAIN_STEPS = 3000


def corpus_splits(tok):
    data = np.array(tok.encode(build_pretrain_corpus()))
    cut = int(len(data) * 0.9)
    return data[:cut], data[cut:]


def lm_loss(model, data, n_batches=8, batch_size=16, seed=1234):
    """Held-out next-character loss on fixed windows (same windows every call)."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(n_batches):
        x, y = get_lm_batch(data, model.context_len, batch_size, rng)
        total += cross_entropy(model(x), y).data.item()
    return total / n_batches


def pretrain(steps=PRETRAIN_STEPS, seed=0, lr=3e-3, batch_size=16, log_every=100):
    tok = make_tokenizer()
    train, held = corpus_splits(tok)
    model = TinyLM(tok.vocab_size, seed=seed)
    opt = Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed + 1)
    history = []
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        x, y = get_lm_batch(train, model.context_len, batch_size, rng)
        loss = cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            history.append({"step": step, "train": loss.data.item(), "held": lm_loss(model, held)})
            print(f"step {step} train {loss.data.item():.3f} held {history[-1]['held']:.3f}", flush=True)
    secs = time.perf_counter() - t0
    return model, tok, history, secs


def main():
    model, tok, history, secs = pretrain()
    CKPT_DIR.mkdir(exist_ok=True)
    np.savez(BASE_PATH, **model.state_dict())
    meta = {"steps": PRETRAIN_STEPS, "seconds": round(secs, 1), "history": history,
            "config": model.config, "n_params": model.n_params()}
    (CKPT_DIR / "base_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {BASE_PATH} after {secs:.1f}s")


def load_base():
    tok = make_tokenizer()
    model = TinyLM(tok.vocab_size)
    with np.load(BASE_PATH) as f:
        model.load_state_dict({k: f[k] for k in f.files})
    return model, tok


if __name__ == "__main__":
    main()
