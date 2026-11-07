"""Baseline model definition, training loop, and inference pipeline."""

from __future__ import annotations

from typing import Any


class BaselineModel:
    """Starter baseline model wrapper."""

    def __init__(self, **params: Any) -> None:
        self.params = params
        self.fitted = False

    def fit(self, X: Any, y: Any) -> "BaselineModel":
        print(f"[src.model] Fitting model with params: {self.params}")
        self.fitted = True
        return self

    def predict(self, X: Any) -> Any:
        if not self.fitted:
            print("[src.model] Warning: Model is not fitted yet.")
        return []
