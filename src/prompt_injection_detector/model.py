"""Logistic regression on hashed word + character n-grams, no numpy needed.

Small on purpose: it trains on the bundled ~500 examples in well under a second,
so the package ships the data instead of a binary model file.
"""

import json
import math
import os
import random
import re
import zlib
from collections import Counter

from .concepts import concept_features
from .rules import normalize, scan

DATA_FILE = os.path.join(os.path.dirname(__file__), "data", "dataset.jsonl")
N_FEATURES = 2 ** 18

# filler words: they get weight from co-occurring with attacks but explain nothing
_STOP = set("""a an the and or but if then this that these those it its is are was were be been to of in on at
for from with by as your you my me i we our us they them he she his her not no do does did can could will would
should may might must just also only all any some here there what which who whom when where how why""".split())


def _h(s):
    return zlib.crc32(s.encode("utf-8")) % N_FEATURES


def features(text, hits=None):
    """Sparse {index: value} vector: L2-normalised n-grams plus the rule hits.

    Feeding the rule hits in as features lets the model learn how much to trust
    each rule, instead of me guessing weights. That cut false positives by
    about two thirds in cross validation.
    """
    norm = normalize(text)
    words = re.findall(r"[a-z]+|[^\sa-z0-9]", norm)
    feats = Counter()
    for w in words:
        feats["w:" + w] += 1
    for a, b in zip(words, words[1:]):
        feats["b:" + a + " " + b] += 1
    padded = f" {norm} "
    for n in (3, 4, 5):
        for i in range(len(padded) - n + 1):
            feats[f"c{n}:" + padded[i:i + n]] += 1
    for f in concept_features(norm):
        feats[f] += 1
    vec = Counter()
    for k, v in feats.items():
        vec[_h(k)] += 1 + math.log(v)      # sublinear tf
    norm2 = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    out = {k: v / norm2 for k, v in vec.items()}
    for h in (scan(text) if hits is None else hits):
        for key in ("R:" + h.rule, "C:" + h.category):
            i = _h(key)
            out[i] = out.get(i, 0.0) + h.weight
    return out


class InjectionClassifier:
    def __init__(self, epochs=30, lr=0.5, l2=1e-4, seed=7):
        self.epochs, self.lr, self.l2, self.seed = epochs, lr, l2, seed
        self.w = {}
        self.b = 0.0

    def fit(self, texts, labels):
        data = [(features(t), y) for t, y in zip(texts, labels)]
        # the data has more benign than malicious rows; weight classes so neither dominates
        pos = sum(labels) or 1
        neg = (len(labels) - pos) or 1
        cw = {1: len(labels) / (2 * pos), 0: len(labels) / (2 * neg)}
        rng = random.Random(self.seed)
        w, b = {}, 0.0
        for epoch in range(self.epochs):
            rng.shuffle(data)
            lr = self.lr / (1 + epoch * 0.1)
            for x, y in data:
                z = b + sum(w.get(i, 0.0) * v for i, v in x.items())
                p = 1 / (1 + math.exp(-max(-30, min(30, z))))
                g = (p - y) * cw[y]
                for i, v in x.items():
                    w[i] = w.get(i, 0.0) * (1 - lr * self.l2) - lr * g * v
                b -= lr * g
        self.w, self.b = w, b
        return self

    def predict_proba(self, text, hits=None):
        x = features(text, hits)
        z = self.b + sum(self.w.get(i, 0.0) * v for i, v in x.items())
        return 1 / (1 + math.exp(-max(-30, min(30, z))))

    def top_terms(self, text, n=5):
        """Which words pushed this text towards 'injection'. For explanations."""
        norm = normalize(text)
        words = set(re.findall(r"[a-z]+", norm))
        scored = []
        for w in words - _STOP:
            if len(w) < 3:
                continue
            score = self.w.get(_h("w:" + w), 0.0)
            if score > 0.05:
                scored.append((w, round(score, 2)))
        return sorted(scored, key=lambda x: -x[1])[:n]

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"b": self.b, "w": {str(k): v for k, v in self.w.items() if abs(v) > 1e-6}}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        m = cls()
        m.b = d["b"]
        m.w = {int(k): v for k, v in d["w"].items()}
        return m


def load_dataset(path=DATA_FILE):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


_default = None


def default_model():
    global _default
    if _default is None:
        rows = load_dataset()
        _default = InjectionClassifier().fit([r["text"] for r in rows], [r["label"] for r in rows])
    return _default
