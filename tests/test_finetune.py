import numpy as np

from forge.data import (NOUNS, VERBS, encode_instruction, instruction_examples, make_tokenizer,
                        split_words)
from forge.finetune import FineTuner, exact_match, knowledge_probe
from forge.pretrain import corpus_splits, lm_loss, load_base


def test_train_and_held_out_words_are_disjoint_and_cover_everything():
    for words in (NOUNS, VERBS):
        train, held = split_words(words)
        assert set(train).isdisjoint(held)
        assert sorted(train + held) == sorted(words)
    train_prompts = {p for _, p, _ in instruction_examples("train")}
    held_prompts = {p for _, p, _ in instruction_examples("held")}
    assert train_prompts.isdisjoint(held_prompts)


def test_instruction_mask_covers_exactly_the_answer_and_period():
    tok = make_tokenizer()
    x, y, m = encode_instruction(tok, "plural of cat is ", "cats.", 16)
    graded = [tok.itos[t] for t, w in zip(y, m) if w == 1.0]
    assert graded == ["cats", "."]
    assert len(x) == len(y) == len(m) == 16


def test_tokenizer_round_trip():
    tok = make_tokenizer()
    s = "past of walk is walked.\n"
    assert tok.decode(tok.encode(s)) == s
    assert tok.unknown("plural of zebra is") == ["zebra"]


def test_base_model_knows_inflections_in_its_own_phrasing():
    """The premise of the whole experiment: the knowledge is in the base."""
    model, tok = load_base()
    assert knowledge_probe(model, tok)["accuracy"] >= 0.8


def test_base_model_cannot_follow_the_instruction_format():
    model, tok = load_base()
    assert exact_match(model, tok, instruction_examples("held"))["accuracy"] <= 0.15


def test_lora_finetune_improves_held_out_accuracy_over_base():
    """Averaged over 3 seeds so one lucky init can't carry it."""
    model, tok = load_base()
    base = exact_match(model, tok, instruction_examples("held"))["accuracy"]
    accs = []
    for seed in range(3):
        ft = FineTuner(seed=seed)
        ft.step(200)
        accs.append(ft.evaluate()["held_accuracy"])
    assert np.mean(accs) >= base + 0.15


def test_lora_finetune_learns_the_training_set():
    ft = FineTuner()
    ft.step(200)
    assert ft.evaluate()["train_accuracy"] >= 0.9
    assert np.mean(ft.losses[-20:]) < np.mean(ft.losses[:20])


def test_finetuning_raises_pretraining_corpus_loss():
    """Forgetting is measured, not assumed absent."""
    model, tok = load_base()
    _, held = corpus_splits(tok)
    before = lm_loss(model, held)
    ft = FineTuner()
    ft.step(200)
    assert ft.evaluate()["corpus_loss"] > before
