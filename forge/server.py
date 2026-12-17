import json
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .bench import BENCH_PATH
from .data import instruction_examples
from .finetune import FineTuner, answer, exact_match, knowledge_probe
from .lora import ALL_PROJECTIONS, ATTENTION, LoRALinear, delta_spectrum
from .pretrain import CKPT_DIR, load_base

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_STEPS = 600


class ResetRequest(BaseModel):
    mode: str = Field("lora", pattern="^(lora|full)$")
    r: int = Field(4, ge=1, le=16)
    alpha: float = Field(8.0, gt=0, le=64)
    targets: str = Field("attention", pattern="^(attention|qv|ffn|all)$")
    seed: int = 0


class StepRequest(BaseModel):
    n: int = Field(20, ge=1, le=100)


class CompareRequest(BaseModel):
    prompt: str = Field("plural of lamb is ", max_length=40)


def create_app():
    app = FastAPI(title="Forge - Real LoRA Fine-tuning")
    lock = threading.Lock()
    base_model, tok = load_base()
    base_eval = exact_match(base_model, tok, instruction_examples("held"))
    probe = knowledge_probe(base_model, tok)
    state = {"ft": FineTuner()}
    base_meta_path = CKPT_DIR / "base_meta.json"
    base_meta = json.loads(base_meta_path.read_text()) if base_meta_path.exists() else {}

    def snapshot():
        ft = state["ft"]
        return {"summary": ft.summary(), "losses": ft.losses}

    @app.get("/api/meta")
    def meta():
        return {
            "project": "Forge-Real-LoRA-Finetuning",
            "config": base_model.config,
            "base_params": base_model.n_params(),
            "pretrain": base_meta,
            "train_examples": [p + a for _, p, a in instruction_examples("train")],
            "held_examples": [p + a for _, p, a in instruction_examples("held")],
            "base_held_accuracy": base_eval["accuracy"],
            "base_held_rows": base_eval["rows"],
            "knowledge_probe": probe,
            "max_steps": MAX_STEPS,
            "vocab": tok.vocab,
        }

    @app.post("/api/reset")
    def reset(req: ResetRequest):
        targets = {"attention": ATTENTION, "qv": ("q", "v"), "ffn": ("fc1", "fc2"), "all": ALL_PROJECTIONS}[req.targets]
        with lock:
            state["ft"] = FineTuner(mode=req.mode, r=req.r, alpha=req.alpha, targets=targets, seed=req.seed)
            return snapshot()

    @app.post("/api/step")
    def step(req: StepRequest):
        with lock:
            ft = state["ft"]
            remaining = MAX_STEPS - len(ft.losses)
            if remaining <= 0:
                raise HTTPException(status_code=400, detail=f"already trained {MAX_STEPS} steps; reset first")
            ft.step(min(req.n, remaining))
            return snapshot()

    @app.get("/api/state")
    def get_state():
        with lock:
            return snapshot()

    @app.post("/api/eval")
    def evaluate():
        with lock:
            ev = state["ft"].evaluate()
            ev["base_held_accuracy"] = base_eval["accuracy"]
            return ev

    @app.post("/api/compare")
    def compare(req: CompareRequest):
        bad = tok.unknown(req.prompt)
        if bad or not tok.encode(req.prompt):
            raise HTTPException(status_code=400, detail=f"prompt uses words outside the model's vocabulary: {bad}")
        with lock:
            return {"prompt": req.prompt, "base": answer(base_model, tok, req.prompt),
                    "tuned": answer(state["ft"].model, tok, req.prompt),
                    "steps": len(state["ft"].losses), "mode": state["ft"].mode}

    @app.get("/api/lora-check")
    def lora_check():
        """Three structural properties, measured on the live model."""
        with lock:
            ft = state["ft"]
            if ft.mode != "lora":
                raise HTTPException(status_code=400, detail="current run is a full fine-tune; reset in LoRA mode")
            base_sd = dict(base_model.state_dict())
            drift = max(float(np.max(np.abs(p.data - base_sd[n]))) for n, p in ft.model.named_parameters())
            probe = [tok.encode(p + a) for _, p, a in instruction_examples("held")[:8]]
            L = min(len(x) for x in probe)
            probe = np.array([x[:L] for x in probe])
            unmerged = ft.model(probe).data
            saved = {}
            for name, parent, attr in ft.model.linears():
                lin = getattr(parent, attr)
                if isinstance(lin, LoRALinear):
                    saved[(id(parent), attr)] = (parent, attr, lin)
                    setattr(parent, attr, lin.merged())
            merged = ft.model(probe).data
            for parent, attr, lin in saved.values():
                setattr(parent, attr, lin)
            spectra = []
            for name, a in ft.adapters.items():
                sv = delta_spectrum(a)
                spectra.append({"name": name, "shape": list(a.base.W.shape), "r": a.r,
                                "singular_values": [float(v) for v in sv[: a.r + 3]],
                                "numerical_rank": int(np.sum(sv > 1e-9 * max(sv.max(), 1e-30))),
                                "delta_norm": float(np.linalg.norm(a.delta_W())),
                                "base_norm": float(np.linalg.norm(a.base.W.data))})
            return {"steps": len(ft.losses), "base_weight_max_drift": drift,
                    "merge_max_abs_diff": float(np.max(np.abs(unmerged - merged))),
                    "adapters": spectra}

    @app.get("/api/bench")
    def bench():
        if not BENCH_PATH.exists():
            raise HTTPException(status_code=404, detail="run `python -m forge.bench` to generate benchmark results")
        return json.loads(BENCH_PATH.read_text())

    app.mount("/web", StaticFiles(directory=str(WEB_DIR), html=True), name="web")

    @app.get("/")
    def root():
        return RedirectResponse(url="/web/index.html")

    return app
