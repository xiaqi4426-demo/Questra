"""Token-clock WSD: set the upcoming update's LR, commit only after success."""
import math
from collections.abc import Mapping


def _integer(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class WSDScheduler:
    def __init__(self, stage: str, total_world_tokens: int, *, warmup_ratio=None,
                 decay_ratio=None, warmup_tokens=None, decay_start_tokens=None,
                 min_lr_ratio=None):
        if stage not in ("cold_start", "autonomous"):
            raise ValueError("unknown training stage")
        self.stage = stage
        self.total_world_tokens = _integer("total_world_tokens", total_world_tokens, 1)
        cold = stage == "cold_start"
        warmup_ratio = (0.065 if cold else 6.55 / 196.0) if warmup_ratio is None else warmup_ratio
        decay_ratio = (0.10 if cold else 0.20) if decay_ratio is None else decay_ratio
        self.min_lr_ratio = (0.20 if cold else 0.10) if min_lr_ratio is None else min_lr_ratio
        for name, value in (("warmup_ratio", warmup_ratio), ("decay_ratio", decay_ratio),
                            ("min_lr_ratio", self.min_lr_ratio)):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        # Round once at construction; clock comparisons never cast tokens to float.
        self.warmup_tokens = _integer("warmup_tokens", round(total_world_tokens * warmup_ratio)
                                      if warmup_tokens is None else warmup_tokens)
        self.decay_start_tokens = _integer("decay_start_tokens",
            total_world_tokens - round(total_world_tokens * decay_ratio)
            if decay_start_tokens is None else decay_start_tokens)
        if not 0 <= self.warmup_tokens <= self.decay_start_tokens <= total_world_tokens:
            raise ValueError("require 0 <= warmup_tokens <= decay_start_tokens <= total_world_tokens")
        self.cum_world_tokens = 0
        self.committed_steps = 0

    def multiplier_at(self, cum_after_step: int) -> float:
        if type(cum_after_step) is not int:
            raise ValueError("cum_after_step must be an integer")
        x = min(max(cum_after_step, 0), self.total_world_tokens)
        a, b, t = self.warmup_tokens, self.decay_start_tokens, self.total_world_tokens
        if t == b and x >= b:
            return float(self.min_lr_ratio)
        if x < a:
            return x / a
        if x <= b:
            return 1.0
        progress = (x - b) / (t - b)
        decay = 1 - progress if self.stage == "cold_start" else (1 + math.cos(math.pi * progress)) / 2
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * decay

    def apply_step_lr(self, optimizer, base_group_lrs: Mapping[str, float] | None = None,
                      cum_after_step: int | None = None) -> dict[str, float]:
        multiplier = self.multiplier_at(cum_after_step)
        updates = []
        for index, group in enumerate(optimizer.param_groups):
            name = group.get("name", str(index))
            base = (group.get("initial_lr", group["lr"]) if base_group_lrs is None
                    else base_group_lrs[name])
            if not math.isfinite(base) or base < 0:
                raise ValueError(f"invalid peak LR for group {name}")
            updates.append((group, name, base))
        result = {}
        for group, name, base in updates:
            # Preserve the peak, so repeated calls cannot compound multipliers.
            group["initial_lr"] = base
            result[name] = group["lr"] = base * multiplier
        return result

    def commit_tokens(self, step_world_tokens: int) -> int:
        self.cum_world_tokens += _integer("step_world_tokens", step_world_tokens)
        self.committed_steps += 1
        return self.cum_world_tokens

    def state_dict(self) -> dict:
        return {name: getattr(self, name) for name in (
            "stage", "total_world_tokens", "warmup_tokens", "decay_start_tokens", "min_lr_ratio",
            "cum_world_tokens", "committed_steps")}

    def load_state_dict(self, state: dict) -> None:
        expected = self.state_dict()
        if set(state) != set(expected):
            raise ValueError("scheduler state fields differ")
        for name in ("total_world_tokens", "warmup_tokens", "decay_start_tokens",
                     "cum_world_tokens", "committed_steps"):
            _integer(name, state[name], int(name == "total_world_tokens"))
        for name in expected.keys() - {"cum_world_tokens", "committed_steps"}:
            if state[name] != expected[name]:
                raise ValueError(f"scheduler configuration differs: {name}")
        self.cum_world_tokens = state["cum_world_tokens"]
        self.committed_steps = state["committed_steps"]
