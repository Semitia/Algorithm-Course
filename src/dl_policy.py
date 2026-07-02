from __future__ import annotations

from typing import Any, Iterable


class DeepPolicy:
    def fit(self, samples: Iterable[Any]) -> None:
        raise NotImplementedError

    def predict_operator(self, state_features: dict) -> int:
        raise NotImplementedError

    def predict_priority(self, job_features: dict) -> float:
        raise NotImplementedError


class DeepPolicyStub(DeepPolicy):
    """Placeholder for a future neural policy; keeps the current solver dependency-light."""

    def fit(self, samples: Iterable[Any]) -> None:
        return None

    def predict_operator(self, state_features: dict) -> int:
        return int(state_features.get("fallback_action", 0))

    def predict_priority(self, job_features: dict) -> float:
        return float(job_features.get("total_processing_time", 0.0))
