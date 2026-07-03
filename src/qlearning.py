from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


class OperatorSelector:
    def select(self, state: int) -> int:
        raise NotImplementedError

    def select_with_features(self, state: int, features: dict) -> int:
        return self.select(state)

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        raise NotImplementedError


@dataclass
class QLearningOperatorSelector(OperatorSelector):
    action_count: int = 6
    alpha: float = 0.2
    gamma: float = 0.8
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 3000
    seed: int = 0
    q_table: Dict[Tuple[int, int], float] = field(default_factory=dict)
    usage_count: Dict[int, int] = field(default_factory=dict)
    improvement_count: Dict[int, int] = field(default_factory=dict)
    step: int = 0

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        for state in range(4):
            for action in range(self.action_count):
                self.q_table[(state, action)] = 0.0
        for action in range(self.action_count):
            self.usage_count[action] = 0
            self.improvement_count[action] = 0

    @property
    def epsilon(self) -> float:
        ratio = min(1.0, self.step / max(1, self.epsilon_decay_steps))
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * ratio

    def select(self, state: int) -> int:
        self.step += 1
        if self.rng.random() < self.epsilon:
            action = self.rng.randrange(self.action_count)
        else:
            action = max(range(self.action_count), key=lambda a: (self.q_table[(state, a)], -a))
        self.usage_count[action] += 1
        return action

    def update(self, state: int, action: int, reward: float, next_state: int) -> None:
        old = self.q_table[(state, action)]
        future = max(self.q_table[(next_state, a)] for a in range(self.action_count))
        self.q_table[(state, action)] = old + self.alpha * (reward + self.gamma * future - old)
        if reward > 0:
            self.improvement_count[action] += 1

    def serializable_q_table(self) -> List[dict]:
        return [
            {"state": state, "action": action, "q": round(value, 6)}
            for (state, action), value in sorted(self.q_table.items())
        ]


def state_from_delta(new_cmax: int, current_cmax: int, best_cmax: int, no_improve_count: int) -> int:
    if new_cmax < best_cmax:
        return 0
    if new_cmax < current_cmax:
        return 1
    if new_cmax <= current_cmax + 3:
        return 2
    return 3 if no_improve_count > 20 else 2


def reward_from_result(new_cmax: int, current_cmax: int, best_cmax: int, accepted: bool) -> int:
    if new_cmax < best_cmax:
        return 10
    if new_cmax < current_cmax:
        return 3
    if new_cmax == current_cmax:
        return 0
    return -1 if accepted else -3
