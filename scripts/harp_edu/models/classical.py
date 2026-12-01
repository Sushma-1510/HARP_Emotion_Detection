"""TF-IDF baselines (logistic regression, linear SVM with calibrated probabilities)."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC


def _features():
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=100_000)),
    ])


def tfidf_lr(C: float = 4.0) -> Pipeline:
    return Pipeline([("feat", _features()),
                     ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))])


def tfidf_svm(C: float = 0.5) -> Pipeline:
    svm = LinearSVC(C=C, class_weight="balanced")
    return Pipeline([("feat", _features()),
                     ("clf", CalibratedClassifierCV(svm, method="sigmoid", cv=3))])


def predict_logits(model: Pipeline, texts) -> np.ndarray:
    """Return log-probabilities so they can be temperature-scaled like neural logits."""
    p = model.predict_proba(list(texts))
    return np.log(np.clip(p, 1e-9, 1))
