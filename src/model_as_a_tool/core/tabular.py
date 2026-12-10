"""sklearn-style wrappers around a model worker that handles tables (TabPFN), so the soft sensor, the
optimiser and classify_window can use it like any other estimator. The data goes to the worker with every
predict call (TabPFN learns in context: "fit" only stores the training rows)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


def tabular_backend(model: str | None = None):
    from ..backends import find_backend

    return find_backend("tabular", model)


def tabular_available() -> bool:
    try:
        tabular_backend()
        return True
    except (KeyError, RuntimeError):
        return False


class TabRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, model: str | None = None):
        self.model = model

    def fit(self, X, y):
        self.backend_ = tabular_backend(self.model)
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y, float)
        return self

    def predict_quantiles(self, X, quantiles=(0.1, 0.5, 0.9)) -> np.ndarray:
        out = self.backend_.tabular("regression", self.X_, self.y_, np.asarray(X, float), list(quantiles))
        return np.array([out["quantiles"][str(float(q))] for q in quantiles])

    def predict(self, X):
        return self.predict_quantiles(X, (0.5,))[0]

    def predict_mean_sd(self, X):
        q = self.predict_quantiles(X, (0.1, 0.5, 0.9))
        return q[1], np.maximum((q[2] - q[0]) / 2.563, 1e-9)


class TabClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, model: str | None = None):
        self.model = model

    def fit(self, X, y):
        self.backend_ = tabular_backend(self.model)
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y).astype(str)
        self.classes_ = np.unique(self.y_)
        return self

    def predict_proba(self, X):
        out = self.backend_.tabular("classification", self.X_, self.y_, np.asarray(X, float))
        cls = list(out["classes"])
        P = np.asarray(out["probabilities"], float)
        return np.column_stack([P[:, cls.index(c)] if c in cls else np.zeros(len(P)) for c in self.classes_])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), 1)]
