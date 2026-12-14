"""In-process whole-window reading."""
from .contract import (
    BoundaryScores, Candidate, Coordinates, PrescribedAction, ReadingBoundary,
    ReadingWindow, RolloutPolicy, RolloutResult, unit_ids,
)
from .sampler import rollout
