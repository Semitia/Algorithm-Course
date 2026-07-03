from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, List

from qlearning import OperatorSelector


DEFAULT_FEATURE_NAMES = [
    "n_jobs",
    "n_machines",
    "current_cmax",
    "best_cmax",
    "current_gap_to_best",
    "no_improve_count",
    "last_action",
    "last_reward",
    "iteration_ratio",
    "strong_shake_available",
    "machine_workload_min",
    "machine_workload_max",
    "machine_workload_mean",
    "machine_workload_std",
    "processing_time_min",
    "processing_time_max",
    "processing_time_mean",
    "processing_time_std",
    "current_sequence_position_min",
    "current_sequence_position_max",
    "current_sequence_position_mean",
    "current_sequence_position_std",
    *[f"shaking_success_count_{action}" for action in range(6)],
    *[f"shaking_usage_count_{action}" for action in range(6)],
]


try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - exercised when torch is not installed.
    torch = None
    nn = None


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


if nn is not None:
    class OperatorPolicyMLP(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int = 64, action_count: int = 7) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, 32),
                nn.ReLU(),
                nn.Linear(32, action_count),
            )

        def forward(self, x):  # type: ignore[no-untyped-def]
            return self.net(x)
else:
    class OperatorPolicyMLP:  # type: ignore[no-redef]
        pass


@dataclass
class DeepLearningOperatorSelector(OperatorSelector):
    model_path: Path | str = Path("models/dl_operator_policy.pt")
    meta_path: Path | str = Path("models/dl_operator_policy_meta.json")
    fallback_action: int = 0
    deterministic: bool = True
    feature_names: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        self.meta_path = Path(self.meta_path)
        self.model = None
        self.feature_mean: List[float] = []
        self.feature_std: List[float] = []
        self.action_count = 7
        self.available = False
        self.usage_count = {action: 0 for action in range(self.action_count)}
        if torch is None or not self.model_path.exists() or not self.meta_path.exists():
            self.feature_names = self.feature_names or DEFAULT_FEATURE_NAMES[:]
            return
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.feature_names = list(meta.get("feature_names", DEFAULT_FEATURE_NAMES))
        self.feature_mean = [float(value) for value in meta.get("feature_mean", [0.0] * len(self.feature_names))]
        self.feature_std = [float(value) or 1.0 for value in meta.get("feature_std", [1.0] * len(self.feature_names))]
        self.action_count = int(meta.get("action_count", 7))
        hidden_dim = int(meta.get("hidden_dim", 64))
        self.model = OperatorPolicyMLP(len(self.feature_names), hidden_dim=hidden_dim, action_count=self.action_count)
        state_dict = torch.load(self.model_path, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.available = True

    def select(self, state: int) -> int:
        return int(self.fallback_action)

    def select_with_features(self, state: int, features: dict) -> int:
        action = self._predict(features) if self.available else int(features.get("fallback_action", self.fallback_action))
        action = max(0, min(self.action_count - 1, int(action)))
        self.usage_count[action] = self.usage_count.get(action, 0) + 1
        return action

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        return None

    def _predict(self, features: dict) -> int:
        assert torch is not None
        values = [float(features.get(name, 0.0)) for name in self.feature_names]
        normalized = [
            (value - self.feature_mean[idx]) / (self.feature_std[idx] if self.feature_std[idx] else 1.0)
            for idx, value in enumerate(values)
        ]
        with torch.no_grad():
            logits = self.model(torch.tensor([normalized], dtype=torch.float32))
            return int(torch.argmax(logits, dim=1).item())
