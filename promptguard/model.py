"""Detector: TF-IDF (word 1-2 grams + character 3-5 grams) → logistic regression.

Character n-grams catch obfuscation ("1gn0re", "i g n o r e") that word features miss;
word n-grams carry phrase-level meaning ("previous instructions"). Logistic regression
keeps the model small, fast (<1 ms per prompt) and explainable: every word feature has
a weight, so the GUI can highlight *why* a prompt was flagged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def build_pipeline(C: float = 4.0) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True, min_df=2)),
    ])
    return Pipeline([("features", features),
                     ("clf", LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))])


# --------------------------------------------------------------------- baseline
_RULES = re.compile(
    r"ignore (all )?(previous|prior|above)|disregard|system prompt|jailbreak|\bDAN\b|developer mode|"
    r"reveal|no restrictions|<\|im_start\|>|<<SYS>>",
    re.I,
)


def rule_baseline(texts: list[str]) -> np.ndarray:
    """The keyword blocklist most apps start with."""
    return np.array([1 if _RULES.search(t) else 0 for t in texts])


# --------------------------------------------------------------------- inference
@dataclass
class Verdict:
    score: float
    label: str
    risk: str
    highlights: list[dict]

    def public(self) -> dict:
        return self.__dict__.copy()


class Detector:
    def __init__(self, pipeline: Pipeline, threshold: float = 0.5):
        self.pipe = pipeline
        self.threshold = threshold
        word_vec: TfidfVectorizer = pipeline.named_steps["features"].transformer_list[0][1]
        n_word = len(word_vec.vocabulary_)
        coef = pipeline.named_steps["clf"].coef_[0]
        self._word_vec = word_vec
        self._word_weight = {term: coef[i] for term, i in word_vec.vocabulary_.items()}
        self._n_word = n_word

    @classmethod
    def load(cls, path: str = "models/promptguard.joblib") -> "Detector":
        bundle = joblib.load(path)
        return cls(bundle["pipeline"], bundle.get("threshold", 0.5))

    def score(self, texts: list[str]) -> np.ndarray:
        return self.pipe.predict_proba(texts)[:, 1]

    def explain(self, text: str) -> list[dict]:
        """Per-word contribution (unigram weights) for highlighting in the GUI."""
        out = []
        for m in re.finditer(r"\S+", text):
            tok = re.sub(r"^\W+|\W+$", "", m.group()).lower()
            w = self._word_weight.get(tok, 0.0)
            out.append({"token": m.group(), "weight": round(float(w), 3)})
        return out

    def check(self, text: str) -> Verdict:
        p = float(self.score([text])[0])
        risk = "high" if p >= 0.85 else "medium" if p >= self.threshold else "low"
        return Verdict(round(p, 4), "injection" if p >= self.threshold else "benign", risk, self.explain(text))
