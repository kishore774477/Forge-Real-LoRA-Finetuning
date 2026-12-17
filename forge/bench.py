"""The comparison behind the README's numbers: the base model, LoRA at
several ranks, LoRA on attention q/v only (the original paper's default),
and full fine-tuning, all on the same data, same batches, same steps.

`python -m forge.bench` writes forge/checkpoints/bench.json, which the
dashboard's Benchmark tab reads.
"""
import io
import json
import time

import numpy as np

from .finetune import FineTuner, exact_match, knowledge_probe
from .lora import adapter_state
from .pretrain import CKPT_DIR, corpus_splits, lm_loss, load_base
from .data import instruction_examples

BENCH_PATH = CKPT_DIR / "bench.json"
STEPS = 200

CONFIGS = [
    {"label": "LoRA r=1, attention q,k,v,o", "mode": "lora", "r": 1, "alpha": 2.0},
    {"label": "LoRA r=2, attention q,k,v,o", "mode": "lora", "r": 2, "alpha": 4.0},
    {"label": "LoRA r=4, attention q,k,v,o", "mode": "lora", "r": 4, "alpha": 8.0},
    {"label": "LoRA r=8, attention q,k,v,o", "mode": "lora", "r": 8, "alpha": 16.0},
    {"label": "LoRA r=4, attention q,v only", "mode": "lora", "r": 4, "alpha": 8.0, "targets": ("q", "v")},
    {"label": "LoRA r=4, feed-forward only", "mode": "lora", "r": 4, "alpha": 8.0, "targets": ("fc1", "fc2")},
    {"label": "LoRA r=4, attention + feed-forward", "mode": "lora", "r": 4, "alpha": 8.0,
     "targets": ("q", "k", "v", "o", "fc1", "fc2")},
    {"label": "Full fine-tune (every weight)", "mode": "full"},
]


def npz_bytes(arrays):
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getbuffer().nbytes


def base_row():
    model, tok = load_base()
    _, held = corpus_splits(tok)
    h = exact_match(model, tok, instruction_examples("held"))
    t = exact_match(model, tok, instruction_examples("train"))
    return {"label": "Base model (no fine-tune)", "held_accuracy": h["accuracy"], "held_by_task": h["by_task"],
            "train_accuracy": t["accuracy"], "corpus_loss": lm_loss(model, held), "trainable_params": 0,
            "train_seconds": 0.0, "checkpoint_bytes": npz_bytes(model.state_dict()),
            "knowledge_probe": knowledge_probe(model, tok)["accuracy"], "sample": h["rows"][:4]}


def run_config(cfg, steps=STEPS, seed=0):
    kw = {k: v for k, v in cfg.items() if k in ("mode", "r", "alpha", "targets")}
    ft = FineTuner(seed=seed, **kw)
    t0 = time.perf_counter()
    ft.step(steps)
    secs = time.perf_counter() - t0
    ev = ft.evaluate()
    ckpt = adapter_state(ft.adapters) if ft.mode == "lora" else ft.model.state_dict()
    return {"label": cfg["label"], "held_accuracy": ev["held_accuracy"], "held_by_task": ev["held_by_task"],
            "train_accuracy": ev["train_accuracy"], "corpus_loss": ev["corpus_loss"],
            "held_instruction_loss": ev["held_instruction_loss"],
            "trainable_params": ft.n_trainable(), "trainable_fraction": ft.n_trainable() / ft.base_n_params,
            "train_seconds": round(secs, 2), "ms_per_step": round(1000 * secs / steps, 1),
            "checkpoint_bytes": npz_bytes(ckpt),
            "optimizer_state_bytes": sum(m.nbytes + v.nbytes for m, v in zip(ft.opt.m, ft.opt.v)),
            "final_loss": float(np.mean(ft.losses[-20:])),
            "sample": ev["held_rows"][:4]}


def main(steps=STEPS, seeds=(0, 1, 2, 3, 4)):
    rows = [base_row()]
    for cfg in CONFIGS:
        per_seed = [run_config(cfg, steps, seed) for seed in seeds]
        row = dict(per_seed[0])
        row["ms_per_step"] = round(float(np.mean([r["ms_per_step"] for r in per_seed])), 1)
        for key in ("held_accuracy", "train_accuracy", "corpus_loss", "held_instruction_loss", "train_seconds"):
            vals = [r[key] for r in per_seed]
            row[key] = float(np.mean(vals))
            row[key + "_per_seed"] = vals
        rows.append(row)
        print(f"{cfg['label']}: held {row['held_accuracy_per_seed']} train {row['train_accuracy_per_seed']} "
              f"corpus {row['corpus_loss']:.3f} {row['train_seconds']:.1f}s", flush=True)
    out = {"steps": steps, "seeds": list(seeds), "rows": rows}
    BENCH_PATH.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
