import numpy as np
import pytest

from forge.autodiff import Tensor, masked_cross_entropy
from forge.data import instruction_arrays, instruction_examples
from forge.finetune import FineTuner
from forge.lora import LoRALinear, apply_lora, adapter_parameters, merge_lora, n_adapter_params
from forge.model import Linear
from forge.pretrain import load_base


def _probe(tok, n=6):
    ex = instruction_examples("held")[:n]
    X, _, _ = instruction_arrays(tok, ex, 16)
    return X


def test_zero_init_B_means_wrapped_model_equals_base_exactly():
    base, tok = load_base()
    X = _probe(tok)
    before = base(X).data.copy()
    apply_lora(base, r=4, alpha=8.0)
    after = base(X).data
    assert np.array_equal(before, after)


def test_merge_matches_unmerged_adapter():
    ft = FineTuner(r=4)
    ft.step(15)
    X = _probe(ft.tok)
    unmerged = ft.model(X).data.copy()
    merge_lora(ft.model)
    merged = ft.model(X).data
    assert np.max(np.abs(unmerged - merged)) < 1e-10
    # and the merged model has no adapters left
    assert not any(isinstance(getattr(p, a), LoRALinear) for _, p, a in ft.model.linears())


def test_base_weights_are_bit_identical_after_lora_training():
    ref, _ = load_base()
    ft = FineTuner(r=4)
    ft.step(20)
    ref_sd = ref.state_dict()
    for name, p in ft.model.named_parameters():
        assert np.array_equal(p.data, ref_sd[name]), name
    # ...while the adapters did move
    assert any(np.abs(a.B.data).max() > 0 for a in ft.adapters.values())


def test_learned_update_has_rank_at_most_r():
    ft = FineTuner(r=2)
    ft.step(15)
    for a in ft.adapters.values():
        sv = np.linalg.svd(a.delta_W(), compute_uv=False)
        assert np.sum(sv > 1e-9 * sv.max()) <= 2


def test_trainable_parameter_count_formula():
    d, dff, L = 48, 96, 2
    ft = FineTuner(r=4)  # default: attention q,k,v,o
    assert n_adapter_params(ft.adapters) == L * 4 * 4 * (d + d) == ft.n_trainable()
    assert ft.n_trainable() / ft.base_n_params < 0.06
    every = FineTuner(r=4, targets=("q", "k", "v", "o", "fc1", "fc2"))
    assert every.n_trainable() == L * (4 * 4 * (d + d) + 4 * (d + dff) + 4 * (dff + d))
    qv = FineTuner(r=4, targets=("q", "v"))
    assert qv.n_trainable() == L * 2 * 4 * (d + d)


def test_full_finetune_trains_everything_and_moves_base():
    ref, _ = load_base()
    ft = FineTuner(mode="full")
    assert ft.n_trainable() == ft.base_n_params
    ft.step(5)
    ref_sd = ref.state_dict()
    assert any(not np.array_equal(p.data, ref_sd[n]) for n, p in ft.model.named_parameters())


def test_lora_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    lin = Linear(rng, 5, 3)
    lora = LoRALinear(lin, r=2, alpha=4.0, rng=rng)
    lora.B.data = rng.normal(size=lora.B.shape)  # non-zero so both A and B get gradient
    x = Tensor(rng.normal(size=(4, 5)), requires_grad=False)
    w = rng.normal(size=(4, 3))

    def f():
        return (lora(x) * Tensor(w, requires_grad=False)).sum()

    out = f()
    for p in adapter_parameters({"x": lora}):
        p.grad = np.zeros_like(p.data)
    out.backward()
    for p in (lora.A, lora.B):
        num = np.zeros_like(p.data)
        for idx in np.ndindex(p.data.shape):
            old = p.data[idx]
            p.data[idx] = old + 1e-6
            hi = f().data.item()
            p.data[idx] = old - 1e-6
            lo = f().data.item()
            p.data[idx] = old
            num[idx] = (hi - lo) / 2e-6
        assert np.max(np.abs(num - p.grad)) < 1e-6


def test_masked_cross_entropy_ignores_masked_positions():
    rng = np.random.default_rng(1)
    logits = Tensor(rng.normal(size=(2, 3, 4)))
    y = np.array([[0, 1, 2], [3, 0, 1]])
    mask = np.array([[0, 1, 1], [0, 0, 1]], dtype=float)
    loss = masked_cross_entropy(logits, y, mask).data.item()
    lp = logits.data - np.log(np.exp(logits.data).sum(-1, keepdims=True))
    expected = -(lp[0, 1, 1] + lp[0, 2, 2] + lp[1, 2, 1]) / 3
    assert loss == pytest.approx(expected, abs=1e-12)
    # changing a masked target changes nothing
    y2 = y.copy()
    y2[0, 0] = 3
    assert masked_cross_entropy(logits, y2, mask).data.item() == pytest.approx(loss, abs=1e-15)


def test_lora_mode_really_freezes_the_base():
    """Frozen weights get no gradient at all, so the engine skips their dW work."""
    ft = FineTuner(r=4)
    ft.step(2)
    assert all(p.grad is None and not p.requires_grad for p in ft.model.parameters())
    assert all(p.grad is not None for p in ft.trainable)
    assert sum(m.nbytes + v.nbytes for m, v in zip(ft.opt.m, ft.opt.v)) == 2 * 8 * ft.n_trainable()
