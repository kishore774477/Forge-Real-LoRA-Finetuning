# Forge — Real LoRA Fine-tuning

**Day 38 of 48** — Week 6 of Phase 2 (Deep Learning Core & Frontier). A real LoRA fine-tuning run:
real gradient updates on real low-rank adapter weights, with the base model's weights frozen and
provably untouched, followed by a real before/after eval on held-out prompts. The base is a small
pretrained transformer (2 layers × 4 heads, 57,513 parameters) built on the Day 36 (Atom) autodiff
engine. No PyTorch, no `peft`, and no download: the base checkpoint was pretrained here, and
`python -m forge.pretrain` regenerates it.

Open: http://127.0.0.1:8470 · API docs: http://127.0.0.1:8470/docs

> **Forge vs. Quilt (Day 8).** Quilt is about *federation and privacy*: whose LoRA updates to trust
> and how to merge them, on simulated clients. Forge has no federation and no simulation. It is one
> real model being fine-tuned end to end, and its subject is the training mechanics themselves.
> The two are complementary, and each README points to the other.

## What makes it different

| | A typical "LoRA demo" | Forge |
|---|---|---|
| The training | `peft.get_peft_model(...)` then `trainer.train()` | The adapter maths, the masked loss, the optimizer and every gradient are in this repo, gradient-checked against finite differences |
| "The base stays frozen" | Asserted | Measured live on the dashboard: base-weight drift after training is exactly **0.0**, and a test checks every base weight is bit-identical |
| Merging | "You can merge the adapter" | The merged and unmerged models are compared on the same inputs: max difference **2.4e-14** |
| Low rank | Asserted | The singular values of every learned update ΔW are shown; at most *r* are non-zero, which is also a test |
| Before/after | A cherry-picked prompt | Exact-match accuracy on **17 held-out words** the fine-tune never saw an instruction for, averaged over 5 seeds, for 8 configurations |
| Cost | — | Trainable parameters, adapter file size, optimizer memory and ms per step, measured for every configuration |

## What you build (per the plan card)

- `forge/data.py` — two datasets from fixed word lists. A **pretraining corpus** of plain sentences
  ("one hen and two hens.", "i walk today and i walked before.") that contains every word's inflected
  form but never an instruction. A small **instruction dataset** in a format the base model has never
  seen ("plural of hen is hens.", "past of walk is walked."), with every 4th word held out of
  fine-tuning entirely.
- `forge/pretrain.py` — pretrains the base model (3,000 steps, 111 s on CPU) and saves
  `forge/checkpoints/base.npz`.
- `forge/lora.py` — `LoRALinear` (y = xW + b + (α/r)·xAB, A Gaussian, B zero), `apply_lora` on
  chosen projections, `merge_lora`, adapter state, and the ΔW spectrum.
- `forge/finetune.py` — the fine-tuning loop in `lora` or `full` mode. The loss is masked to the answer
  tokens only, as in standard instruction tuning. In LoRA mode the base is frozen for real
  (`requires_grad=False`), so the autodiff engine skips every gradient it doesn't need. Also the
  held-out exact-match eval, and a "knowledge probe" that asks the base about held-out words in its own
  pretraining phrasing.
- `forge/bench.py` — the comparison behind the numbers below: 8 configurations × 5 seeds × 200 steps.
- `forge/server.py` + `web/` — four tabs: **Fine-tune** (train live with a loss curve, then run the
  held-out eval), **Side by side** (the same prompt from the base and the fine-tuned model), **LoRA
  math** (drift, merge check, ΔW singular values, all measured on the live run) and **Benchmark**.

## The AI question

Forge *is* the fine-tuning, so calling Ollama or the cloud Qwen endpoint would replace the thing
being demonstrated. Nothing is wired in. A real fine-tune of the local `qwen3.5:2b` would need a GPU
training stack and its full weights, neither of which this series assumes you have.

## Quickstart

```powershell
start.bat
```
or
```powershell
cd "Forge-Real-LoRA-Finetuning"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```
Click **Train 200 steps** (about 11 s), then **Evaluate now**, then try the **Side by side** tab.
To regenerate the shipped files: `python -m forge.pretrain` (about 2 minutes), then
`python -m forge.bench` (about 2 minutes).

## Run the tests

```powershell
python -m pytest -q
```
23 tests. LoRA mechanics: a zero-initialised B makes the wrapped model exactly equal to the base;
merge equals unmerged to 1e-10; base weights are bit-identical after training while the adapters
moved; every ΔW has rank ≤ r; the trainable-parameter formula for each target set; full fine-tuning
moves the base; LoRA mode really freezes the base (no gradients, optimizer state = 2 × 8 bytes per
adapter weight); and the LoRA gradient matches finite differences. The experiment: train and held-out
words are disjoint; the loss mask covers exactly the answer and the period; the base knows the
inflections in its own phrasing (≥ 80%) but can't follow the instruction format (≤ 15%); LoRA improves
held-out accuracy over the base, averaged over 3 seeds; it learns the training set; and fine-tuning
raises the pretraining-corpus loss. Plus the API.

## What this project found, including the parts that were less clean than hoped

All numbers are 200 steps, batch 16, means over 5 seeds (`forge/checkpoints/bench.json`).

| Configuration | Trainable params | Held-out exact match | Seed range | Adapter file | Optimizer state | ms/step |
|---|---|---|---|---|---|---|
| Base model, no fine-tune | 0 | **5.9%** | — | — | — | — |
| LoRA r=1, attention q,k,v,o | 768 (1.3%) | **41.2%** | 12–59% | 10.2 KB | 12 KB | 16.1 |
| LoRA r=2, attention | 1,536 | 38.8% | 24–53% | 16.2 KB | 24 KB | 15.1 |
| LoRA r=4, attention (dashboard default) | 3,072 (5.3%) | 34.1% | 12–47% | 28.2 KB | 48 KB | 15.6 |
| LoRA r=8, attention | 6,144 | 31.8% | 24–59% | 52.2 KB | 96 KB | 16.3 |
| LoRA r=4, q,v only | 1,536 | 37.6% | 29–47% | 14.1 KB | 24 KB | 14.5 |
| LoRA r=4, feed-forward only | 2,304 | 11.8% | 0–24% | 20.1 KB | 36 KB | 13.2 |
| LoRA r=4, attention + feed-forward | 5,376 | 29.4% | 18–41% | 48.3 KB | 84 KB | 20.8 |
| Full fine-tune, every weight | 57,513 (100%) | 31.8% | 24–41% | 459 KB | 899 KB | 18.7 |

- **The knowledge was already in the base, and the format wasn't.** Asked in its own pretraining
  phrasing ("one hen and two ___"), the base gets 94% of held-out words right. Asked in the instruction
  format, it gets 6%, usually answering `plural.`. Fine-tuning has to teach the format, not the
  facts, which is the situation LoRA is designed for.
- **The smallest adapter generalized best.** Rank 1 (768 weights, 1.3% of the model) averaged 41%
  held-out, and accuracy fell as rank grew (r=8: 32%). Every configuration reached 100% on the training
  words, so the extra capacity went into memorizing those 53 examples. Full fine-tuning (75× more
  trainable weights than r=1) did no better than r=8.
- **Where the adapter goes matters more than its size.** Attention-only adapters beat feed-forward-only
  ones at the same rank (34% vs. 12%). Adding feed-forward adapters to attention ones made things worse
  (29%).
- **The seed matters as much as the configuration.** With 17 held-out words, one word is 5.9 points,
  and a single configuration's seeds span as much as 12–59%. The ranking above is suggestive, not
  significant. That is why the tests compare averages over several seeds and never a single run.
- **The result is real, but most held-out answers are still wrong.** Wrong answers are mostly another
  training answer in the right shape (`plural of frog is kites.`). The model learned the format and the
  `-s`/`-ed` shape, but often pulls the wrong word from its vocabulary.
- **LoRA did not protect the pretraining knowledge here.** Every fine-tune raised the held-out loss
  on the pretraining corpus (base 2.47). LoRA ended at 2.95–3.36, *worse* than full fine-tuning (2.75).
  This contradicts the usual "LoRA forgets less" story. However, LoRA ran at learning rate 1e-2 and full
  fine-tuning at 1e-3 (each tuned to converge in 200 steps), so the comparison is confounded and isn't
  a clean test.
- **The cost savings are real but smaller in time than in memory.** The r=4 adapter file is 16× smaller
  than a full checkpoint (28.2 KB vs. 459 KB, sizes in KiB), and its optimizer state is 19× smaller. Per-step time
  only fell from 18.7 to 15.6 ms. At this size, Python overhead per operation dominates, and the frozen
  forward pass is still fully paid. (Before the base was frozen for real, LoRA took 21 ms per step,
  because it computed every base gradient and threw it away.)
- **The pretrained base is itself overfit.** Held-out pretraining loss was lowest (1.75) around step
  500 and rose to 2.47 by step 3,000, while training loss kept falling. The shipped checkpoint is from
  step 3,000. It still knows the held-out inflections (the 94% probe), but an early-stopped base might
  transfer differently. That wasn't tested.

## Limitations

- **A small model and a word-level task.** 57K parameters, a 201-word vocabulary, and two regular
  inflection rules. The mechanics (frozen base, low-rank update, merge, masked loss) are exactly what
  is used on billion-parameter models, but none of the accuracy numbers transfer to them.
- **Word-level tokens.** The answer `hens` is its own token, so "applying the rule" means choosing the
  right vocabulary entry, not spelling it. (The code notes that character-level tokens were tried first; a model
  this small couldn't use them in the time budget.)
- **17 held-out words**, so accuracy moves in 5.9-point steps and the seed variance is large.
- **One learning rate per mode**, not a sweep, which confounds the forgetting comparison above.
- **CPU numpy, float64.** No GPU path, no mixed precision, no QLoRA-style quantized base.
