"""Two datasets, built deterministically from fixed word lists:

1. A *pretraining* corpus of plain English-like sentences ("the cats
   walked to the barn.") that uses every word in both its base and its
   inflected form, so the base model learns how the words are spelled.
   Two of its sentence templates ("one hen and two hens.", "i walk
   today and i walked before.") put a word next to its inflected form,
   so the *knowledge* of how to inflect every word, held-out words
   included, is in pretraining. It never contains an instruction.
2. A small *instruction* dataset in a format the base model has never
   seen: "plural of cat is cats." and "past of walk is walked." Every
   word is assigned to train or held-out once, up front, so the held-out
   eval asks about words the fine-tune never saw an instruction for.

Tokens are whole words. Every word the instructions use ("plural",
"past", "of", "is") also appears in ordinary pretraining sentences, as
it would for a real base model -- only the *format* is new.
"""
import re

import numpy as np

NOUNS = [
    "cat", "dog", "bird", "frog", "duck", "goat", "lamb", "horse", "pig", "bee",
    "ant", "hen", "owl", "bat", "rat", "bear", "seal", "crab", "worm", "moth",
    "ship", "boat", "car", "tree", "rock", "lake", "road", "hill", "farm", "barn",
    "tent", "drum", "bell", "kite", "book", "lamp", "desk", "ring", "coin", "cup",
]
VERBS = [
    "walk", "jump", "talk", "look", "cook", "pull", "push", "kick", "lift", "pick",
    "pack", "melt", "fill", "call", "help", "rest", "wash", "yell", "paint", "plant",
    "point", "print", "start", "turn", "learn", "burn", "climb", "clean", "kill", "roll",
]
ADJ = ["big", "small", "red", "old", "new", "wet", "cold", "warm", "dark", "loud"]
PLACES = ["the barn", "the lake", "the road", "the hill", "the farm", "the tent", "the rock"]

HELD_OUT_EVERY = 4  # every 4th word in each list is held out of fine-tuning


def plural(noun):
    return noun + "s"


def past(verb):
    return verb + "ed"


def split_words(words):
    train = [w for i, w in enumerate(words) if i % HELD_OUT_EVERY != HELD_OUT_EVERY - 1]
    held = [w for i, w in enumerate(words) if i % HELD_OUT_EVERY == HELD_OUT_EVERY - 1]
    return train, held


def build_pretrain_corpus(n_sentences=1600, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sentences):
        noun = NOUNS[rng.integers(len(NOUNS))]
        verb = VERBS[rng.integers(len(VERBS))]
        adj = ADJ[rng.integers(len(ADJ))]
        place = PLACES[rng.integers(len(PLACES))]
        form = rng.integers(11)
        if form == 0:
            s = f"the {noun} {verb}s to {place}."
        elif form == 1:
            s = f"the {plural(noun)} {past(verb)} to {place}."
        elif form == 2:
            s = f"a {adj} {noun} can {verb}."
        elif form == 3:
            s = f"two {adj} {plural(noun)} {verb} at {place}."
        elif form == 4:
            s = f"the {noun} {past(verb)} the {adj} {noun}."
        elif form == 5:
            s = f"many {plural(noun)} {past(verb)} near {place}."
        elif form == 6:
            s = f"one {noun} and two {plural(noun)}."
        elif form == 7:
            s = f"i {verb} today and i {past(verb)} before."
        elif form == 8:
            s = f"the {noun} of {place} is {adj}."
        elif form == 9:
            s = f"in the past the {noun} {past(verb)}."
        else:
            s = f"the word {plural(noun)} is plural."
        out.append(s)
    return " ".join(out) + "\n"


def instruction_examples(split="train"):
    """List of (task, prompt, answer). The answer ends with '.' so the
    model has to learn where to stop, not just what to write."""
    n_train, n_held = split_words(NOUNS)
    v_train, v_held = split_words(VERBS)
    nouns = n_train if split == "train" else n_held
    verbs = v_train if split == "train" else v_held
    ex = [("plural", f"plural of {n} is ", plural(n) + ".") for n in nouns]
    ex += [("past", f"past of {v} is ", past(v) + ".") for v in verbs]
    return ex


TOKEN_RE = re.compile(r"[a-z]+|\.|\n")


class WordTokenizer:
    """Word-level: every word, '.', and newline is one token. (Day 36's
    char-level tokenizer was tried first; see the README for why a model
    this small could not use it here.)"""

    def __init__(self, text):
        self.vocab = sorted(set(TOKEN_RE.findall(text)))
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.itos = {i: c for c, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.vocab)

    def unknown(self, s):
        return [w for w in TOKEN_RE.findall(s) if w not in self.stoi]

    def encode(self, s):
        return [self.stoi[w] for w in TOKEN_RE.findall(s) if w in self.stoi]

    def decode(self, ids):
        out = " ".join(self.itos[i] for i in ids)
        return out.replace(" .", ".").replace(" \n", "\n").replace("\n ", "\n")


def make_tokenizer():
    text = build_pretrain_corpus()
    for _, p, a in instruction_examples("train") + instruction_examples("held"):
        text += p + a + "\n"
    return WordTokenizer(text)


def get_lm_batch(data, context_len, batch_size, rng):
    starts = rng.integers(0, len(data) - context_len - 1, size=batch_size)
    x = np.stack([data[s:s + context_len] for s in starts])
    y = np.stack([data[s + 1:s + context_len + 1] for s in starts])
    return x, y


def encode_instruction(tok, prompt, answer, context_len):
    """Left-aligned sequence plus a loss mask that is 1 only on answer
    tokens: the model is graded on what it writes, not on reproducing
    the prompt it was given (standard instruction-tuning masking).
    Padding sits *after* the answer, so under a causal mask it can't
    influence any position the loss looks at."""
    ids = tok.encode(prompt + answer + "\n")
    p = len(tok.encode(prompt))
    assert len(ids) <= context_len + 1, (prompt, answer)
    x = ids[:-1]
    y = ids[1:]
    mask = [0.0] * (p - 1) + [1.0] * (len(y) - p) + [0.0]  # answer + '.', not the newline
    pad = context_len - len(x)
    filler = tok.stoi["\n"]
    x = x + [filler] * pad
    y = y + [filler] * pad
    mask = mask + [0.0] * pad
    return x, y, mask


def instruction_arrays(tok, examples, context_len):
    xs, ys, ms = zip(*(encode_instruction(tok, p, a, context_len) for _, p, a in examples))
    return np.array(xs), np.array(ys), np.array(ms)
