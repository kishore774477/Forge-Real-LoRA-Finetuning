"""The fine-tuning run itself, in either of two modes:

- "lora": base weights frozen, rank-r adapters on the chosen projections,
  only the adapters reach the optimizer;
- "full": every parameter trainable (the comparison LoRA is meant to
  approximate at a fraction of the trainable parameters).

Both train on the same masked instruction loss, the same batches, for
the same steps, so the two can be compared honestly.
"""
import time

import numpy as np

from .autodiff import masked_cross_entropy
from .data import NOUNS, VERBS, instruction_arrays, instruction_examples, past, plural, split_words
from .lora import DEFAULT_TARGETS, adapter_parameters, apply_lora, n_adapter_params
from .model import Adam
from .pretrain import corpus_splits, lm_loss, load_base


def answer(model, tok, prompt, max_new=12):
    ids = tok.encode(prompt)
    out = model.generate(ids, max_new, stop_ids=(tok.stoi["."], tok.stoi["\n"]))
    return tok.decode(out[len(ids):])


def exact_match(model, tok, examples):
    rows = []
    for task, prompt, target in examples:
        got = answer(model, tok, prompt)
        rows.append({"task": task, "prompt": prompt, "target": target, "got": got, "ok": got == target})
    acc = sum(r["ok"] for r in rows) / len(rows)
    by_task = {}
    for t in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == t]
        by_task[t] = sum(r["ok"] for r in sub) / len(sub)
    return {"accuracy": acc, "by_task": by_task, "rows": rows}


def knowledge_probe(model, tok):
    """Does the model know the held-out inflections in the phrasing it
    was *pretrained* on? ("one hen and two" -> "hens.") If it doesn't,
    no fine-tune of the instruction format can be expected to surface it."""
    _, nh = split_words(NOUNS)
    _, vh = split_words(VERBS)
    cases = [(f"one {n} and two ", plural(n) + ".") for n in nh]
    cases += [(f"i {v} today and i ", past(v) + " before.") for v in vh]
    rows = [{"prompt": p, "target": t, "got": answer(model, tok, p, max_new=4)} for p, t in cases]
    for r in rows:
        r["ok"] = r["got"] == r["target"]
    return {"accuracy": sum(r["ok"] for r in rows) / len(rows), "rows": rows}


class FineTuner:
    def __init__(self, mode="lora", r=4, alpha=8.0, targets=DEFAULT_TARGETS, lr=None,
                 batch_size=16, seed=0):
        self.model, self.tok = load_base()
        self.mode = mode
        self.base_n_params = self.model.n_params()
        if mode == "lora":
            self.adapters = apply_lora(self.model, r=r, alpha=alpha, targets=targets, seed=seed)
            self.trainable = adapter_parameters(self.adapters)
            # Freeze the base for real: with requires_grad off, the autodiff engine skips every
            # dW matmul for frozen weights and never back-propagates into the embedding table.
            for p in self.model.parameters():
                p.requires_grad = False
                p.grad = None
            lr = lr or 1e-2
        elif mode == "full":
            self.adapters = {}
            self.trainable = self.model.parameters()
            lr = lr or 1e-3
        else:
            raise ValueError("mode must be 'lora' or 'full'")
        self.r, self.alpha, self.lr = r, alpha, lr
        self.opt = Adam(self.trainable, lr=lr)
        self.rng = np.random.default_rng(seed + 7)
        self.batch_size = batch_size
        self.train_ex = instruction_examples("train")
        self.held_ex = instruction_examples("held")
        self.X, self.Y, self.M = instruction_arrays(self.tok, self.train_ex, self.model.context_len)
        _, self.corpus_held = corpus_splits(self.tok)
        self.losses = []
        self.train_seconds = 0.0

    def n_trainable(self):
        return sum(p.data.size for p in self.trainable)

    def step(self, n=1):
        t0 = time.perf_counter()
        for _ in range(n):
            idx = self.rng.integers(0, len(self.X), size=self.batch_size)
            loss = masked_cross_entropy(self.model(self.X[idx]), self.Y[idx], self.M[idx])
            for p in self.trainable:
                p.grad = np.zeros_like(p.data)
            loss.backward()
            self.opt.step()
            self.losses.append(loss.data.item())
        self.train_seconds += time.perf_counter() - t0
        return self.losses

    def instruction_loss(self, split="held"):
        ex = self.held_ex if split == "held" else self.train_ex
        X, Y, M = instruction_arrays(self.tok, ex, self.model.context_len)
        return masked_cross_entropy(self.model(X), Y, M).data.item()

    def evaluate(self):
        held = exact_match(self.model, self.tok, self.held_ex)
        train = exact_match(self.model, self.tok, self.train_ex)
        return {
            "held_accuracy": held["accuracy"],
            "held_by_task": held["by_task"],
            "train_accuracy": train["accuracy"],
            "held_rows": held["rows"],
            "held_instruction_loss": self.instruction_loss("held"),
            "corpus_loss": lm_loss(self.model, self.corpus_held),
        }

    def summary(self):
        return {
            "mode": self.mode,
            "r": self.r if self.mode == "lora" else None,
            "alpha": self.alpha if self.mode == "lora" else None,
            "lr": self.lr,
            "base_params": self.base_n_params,
            "trainable_params": self.n_trainable(),
            "trainable_fraction": self.n_trainable() / self.base_n_params,
            "adapter_params": n_adapter_params(self.adapters),
            "steps": len(self.losses),
            "train_seconds": round(self.train_seconds, 2),
        }
