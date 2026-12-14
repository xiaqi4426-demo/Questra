"""Portable whole-window trajectories. No pool addresses or tensors cross this boundary."""
from dataclasses import dataclass
from typing import Literal, Mapping

from questra_core.protocol import Event, EventKind
from questra_core.rng import derive_seed


def unit_ids(unit):
    return tuple(unit["token_ids"] if isinstance(unit, Mapping) else unit)


@dataclass(frozen=True)
class Candidate:
    content: tuple[int, ...]
    exit_kind: Literal["natural_to_world", "force_return_world"]

    @property
    def events(self):
        body = (Event(EventKind.SELF_WRITE, self.content),) if self.content else ()
        exit_event = (EventKind.SWITCH_TO_WORLD if self.exit_kind == "natural_to_world"
                      else EventKind.FORCE_RETURN_WORLD)
        return Event(EventKind.SWITCH_TO_SELF), *body, Event(exit_event)


@dataclass(frozen=True)
class PrescribedAction:
    enter: bool
    candidates: tuple[Candidate, ...] = ()


@dataclass(frozen=True)
class RolloutPolicy:
    weight_version: str
    K: int
    M_max: int
    S_win_max: int
    run_seed: int
    step: int = 0
    phase: str = "autonomous"
    backend: str = "auto"
    max_active: int = 32
    max_groups: int = 8
    prescribed: Mapping[tuple[str, int], PrescribedAction] | None = None
    decode_cuda_graph: bool = True
    calibration: bool = False
    # Optional next-unit GS + SelfMod ablations on real main entries.
    slices: frozenset[tuple[str, int]] = frozenset()

    def __post_init__(self):
        if (type(self.M_max) is not int or type(self.S_win_max) is not int
                or not self.S_win_max >= self.M_max >= 1):
            raise ValueError("integer budgets must satisfy S_win_max >= M_max >= 1")
        if min(self.K, self.max_active, self.max_groups) < 1:
            raise ValueError("K and queue capacities must be positive")


@dataclass(frozen=True)
class Coordinates:
    run_seed: int
    phase: str
    step: int
    window_occurrence: str
    cut: int

    def seed(self, purpose, candidate=0):
        # Self uses the action index as the counter of this candidate's stream.
        return derive_seed(self.run_seed, self.phase, step=self.step, window_id=self.window_occurrence,
                           boundary_idx=self.cut, candidate_idx=candidate, stream_tag=purpose)


@dataclass(frozen=True)
class ReadingBoundary:
    parent: int  # Offset into the one main event chain, just before the decision.
    s_used: int
    can_add_self: bool
    entered_self: bool
    candidates: tuple[Candidate, ...]
    selected_idx: int | None
    rng: Coordinates
    main: Candidate | None = None  # Candidate 1 by reference, or the only draw in main_only.
    start_projection: float | None = None
    logz_doc: float | None = None
    p_start: float = 0.
    main_nll: float = 0.
    disabled_nll: float | None = None

    @property
    def suffixes(self):
        return tuple(candidate.events for candidate in self.candidates)


@dataclass(frozen=True)
class BoundaryScores:
    baseline_nll: float
    candidate_nll: tuple[float, ...]
    p_start: float
    target_count: int
    sampled_logq: tuple[float, ...] = ()
    main_eos_nll: float = 0.

    @property
    def delta(self):
        return tuple((self.baseline_nll - value) / self.target_count for value in self.candidate_nll)


@dataclass(frozen=True)
class ReadingWindow:
    row: dict
    boundaries: tuple[ReadingBoundary, ...]
    main_events: tuple[Event, ...]
    weight_version: str
    scores: tuple[BoundaryScores, ...]
    initial_nll: float = 0.
    main_eos_nll: float = 0.


@dataclass(frozen=True)
class RolloutResult:
    windows: tuple[ReadingWindow, ...]
    prefill_generate_seconds: float
    scoring_seconds: float
    decode_graph_replays: int
