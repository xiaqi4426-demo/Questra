"""Persisted, rank-independent update membership and deterministic LPT placement."""
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
import hashlib
import heapq
import json
from pathlib import Path
from statistics import median

from questra_core.rng import derive_seed

PLANNER_VERSION = "2.0"


@dataclass(frozen=True)
class WindowMeta:
    window_id: str
    document_id: str
    split: str
    primary_bucket: int
    sub_bucket: str | None
    language: str
    is_doc_end: bool
    is_core_letter: bool
    n_units: int
    n_world_tokens: int
    utf8_bytes: int
    train_world_target_tokens: int
    n_sup_tokens: int
    estimated_work_tokens: int
    window_index: int = 0


@dataclass(frozen=True)
class StepPlan:
    step: int
    window_ids: tuple[str, ...]
    world_tokens: int  # Raw corpus coverage only. The clock counts train_world_target_tokens.
    train_world_target_tokens: int
    sup_tokens: int
    unique_documents: int
    cum_world_tokens_after: int


def _digest(data):
    payload = {k: v for k, v in data.items() if k != "plan_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _count(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _distribution(values):
    return dict(min=min(values), median=median(values), max=max(values)) if values else dict(min=0, median=0, max=0)


@dataclass(frozen=True)
class UpdatePlan:
    planner_version: str
    stage: str
    split: str
    plan_seed: int
    dataset_manifest_sha256: str
    target_batch_world_tokens: int
    total_steps: int
    total_windows: int
    total_world_tokens: int
    total_sup_tokens: int
    steps: tuple[StepPlan, ...]
    summary_stats: dict
    plan_sha256: str

    def to_dict(self):
        return asdict(self)

    def to_json(self, path=None):
        text = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_dict(cls, data):
        if _digest(data) != data["plan_sha256"]:
            raise ValueError("plan_sha256 mismatch")
        steps = tuple(StepPlan(**(step | {"window_ids": tuple(step["window_ids"])})) for step in data["steps"])
        plan = cls(**(data | {"steps": steps}))
        plan._validate()
        return plan

    @classmethod
    def from_json(cls, path_or_json):
        raw = str(path_or_json)
        return cls.from_dict(json.loads(raw if raw.lstrip().startswith("{") else Path(raw).read_text(encoding="utf-8")))

    def _validate(self):
        if self.planner_version != PLANNER_VERSION or self.stage not in ("cold_start", "autonomous"):
            raise ValueError("unsupported planner version or stage")
        _count("target_batch_world_tokens", self.target_batch_world_tokens, 1)
        for name in ("total_steps", "total_windows", "total_world_tokens", "total_sup_tokens"):
            _count(name, getattr(self, name))
        ids, cumulative, supervised = set(), 0, 0
        for index, step in enumerate(self.steps):
            for name in ("step", "world_tokens", "train_world_target_tokens", "sup_tokens",
                         "unique_documents", "cum_world_tokens_after"):
                _count(name, getattr(step, name))
            if step.step != index:
                raise ValueError("step indices must be contiguous from zero")
            if not step.window_ids or not 1 <= step.unique_documents <= len(step.window_ids):
                raise ValueError("invalid step window/document count")
            if step.world_tokens < len(step.window_ids):
                raise ValueError("step world_tokens smaller than window count")
            for wid in step.window_ids:
                if not isinstance(wid, str) or not wid or wid in ids:
                    raise ValueError("duplicate or invalid window_id")
                ids.add(wid)
            cumulative += step.train_world_target_tokens
            supervised += step.sup_tokens
            if step.cum_world_tokens_after != cumulative:
                raise ValueError("step cumulative count mismatch")
        if (self.total_steps, self.total_windows, self.total_world_tokens, self.total_sup_tokens) != (
                len(self.steps), len(ids), cumulative, supervised):
            raise ValueError("plan total counts mismatch")
        for key, expected in (("total_steps", len(self.steps)),
                              ("world_tokens", _distribution([s.train_world_target_tokens for s in self.steps])),
                              ("raw_world_tokens", sum(s.world_tokens for s in self.steps)),
                              ("unique_documents", _distribution([s.unique_documents for s in self.steps]))):
            if self.summary_stats.get(key) != expected:
                raise ValueError(f"plan summary mismatch: {key}")


def _mixed_order(metas, seed):
    # Length strata are powers of two. Each stratum gets its actual token share,
    # so a dataset's five-bucket mixture is preserved without resampling.
    strata = defaultdict(list)
    for meta in metas:
        strata[meta.primary_bucket, meta.n_world_tokens.bit_length() - 1].append(meta)
    queues, totals, used, heap = {}, {}, {}, []
    for key, rows in sorted(strata.items()):
        rows.sort(key=lambda m: (derive_seed(seed, "update_plan", window_id=m.window_id), m.window_id))
        queues[key] = deque(rows)
        totals[key] = sum(m.n_world_tokens for m in rows)
        used[key] = 0
        heapq.heappush(heap, (Fraction(0), key))
    while heap:
        _, key = heapq.heappop(heap)
        meta = queues[key].popleft()
        yield meta
        used[key] += meta.n_world_tokens
        if queues[key]:
            heapq.heappush(heap, (Fraction(used[key], totals[key]), key))


def build_update_plan(window_metas: Sequence[WindowMeta], *, stage: str, split: str,
                      plan_seed: int, dataset_manifest_sha256: str,
                      target_batch_world_tokens: int, min_tail_ratio: float = 0.25,
                      core_letter_exposures: Sequence[Sequence[str]] | None = None) -> UpdatePlan:
    if stage not in ("cold_start", "autonomous"):
        raise ValueError("unknown training stage")
    _count("target_batch_world_tokens", target_batch_world_tokens, 1)
    if type(plan_seed) is not int:
        raise ValueError("plan_seed must be an integer")
    if not 0 <= min_tail_ratio <= 1:
        raise ValueError("min_tail_ratio must be in [0, 1]")
    seen, metas = set(), []
    for meta in window_metas:
        if not meta.window_id or not meta.document_id or meta.window_id in seen:
            raise ValueError("window_id must be unique and document_id nonempty")
        seen.add(meta.window_id)
        for name in ("n_units", "n_world_tokens", "utf8_bytes", "train_world_target_tokens",
                     "n_sup_tokens", "estimated_work_tokens"):
            _count(name, getattr(meta, name), int(name == "n_world_tokens"))
        if type(meta.primary_bucket) is not int or not 0 <= meta.primary_bucket < 5:
            raise ValueError("primary_bucket must be in 0..4")
        if meta.split == split:
            metas.append(meta)

    docs = defaultdict(deque)
    for position, meta in enumerate(_mixed_order(metas, plan_seed)):
        docs[meta.document_id].append((position, meta))
    total = sum(m.train_world_target_tokens for m in metas)
    expected_steps = (total + target_batch_world_tokens - 1) // target_batch_world_tokens
    # Older callers without groups retain per-window spacing.
    core_counts = {doc: sum(m.is_core_letter for _, m in rows) for doc, rows in docs.items()}
    gaps = {doc: max(1, expected_steps // count) for doc, count in core_counts.items() if count}

    exposure_index, exposure_starts = {}, {}
    if core_letter_exposures is not None:
        by_id = {m.window_id: m for m in metas}
        ids = [wid for exposure in core_letter_exposures for wid in exposure]
        if (any(not exposure for exposure in core_letter_exposures)
                or len(ids) != len(set(ids))
                or set(ids) != {m.window_id for m in metas if m.is_core_letter}):
            raise ValueError("core_letter_exposures must partition the core windows in this split")
        if ids:
            core_docs = {by_id[wid].document_id for wid in ids}
            if len(core_docs) != 1:
                raise ValueError("core letter exposures must belong to one document")
            doc = next(iter(core_docs))
            # The manifest orders each exposure by window_index, independent of ID spelling.
            ids = [wid for exposure in core_letter_exposures
                   for wid in sorted(exposure, key=lambda wid: by_id[wid].window_index)]
            docs[doc] = deque((i, by_id[wid]) for i, wid in enumerate(ids))
            exposure_index = {wid: i for i, exposure in enumerate(core_letter_exposures) for wid in exposure}
            gaps[doc] = max(1, expected_steps // len(core_letter_exposures))

    def priority(doc):
        pos, meta = docs[doc][0]
        # Start core material early enough that its later windows can be spaced.
        return (-1 if meta.is_core_letter else pos, doc)

    ready = [priority(doc) for doc in docs]
    heapq.heapify(ready)
    waiting, batches = [], []
    while ready or waiting:
        step = len(batches)
        while waiting and waiting[0][0] <= step:
            _, doc = heapq.heappop(waiting)
            heapq.heappush(ready, priority(doc))
        if not ready:
            # Only spacing-constrained leftovers remain. Make progress without
            # empty updates, skipped indices, duplication, or indefinite waiting.
            _, doc = heapq.heappop(waiting)
            heapq.heappush(ready, priority(doc))
        batch, tokens = [], 0
        while ready and tokens < target_batch_world_tokens:
            _, doc = heapq.heappop(ready)
            _, meta = docs[doc].popleft()
            batch.append(meta)
            tokens += meta.train_world_target_tokens
            if meta.window_id in exposure_index:
                exposure = exposure_index[meta.window_id]
                exposure_starts.setdefault(exposure, step)
            if docs[doc]:
                available = step + (gaps[doc] if meta.is_core_letter else 1)
                if meta.window_id in exposure_index:
                    next_exposure = exposure_index[docs[doc][0][1].window_id]
                    available = (step + 1 if next_exposure == exposure else
                                 max(step + 1, exposure_starts[exposure] + gaps[doc]))
                heapq.heappush(waiting, (available, doc))
        batches.append(batch)
    if len(batches) >= 2 and sum(m.train_world_target_tokens for m in batches[-1]) < target_batch_world_tokens * min_tail_ratio:
        batches[-2].extend(batches.pop())

    steps, cumulative = [], 0
    for index, batch in enumerate(batches):
        targets = sum(m.train_world_target_tokens for m in batch)
        cumulative += targets
        steps.append(StepPlan(index, tuple(m.window_id for m in batch),
                              sum(m.n_world_tokens for m in batch), targets,
                              sum(m.n_sup_tokens for m in batch), len({m.document_id for m in batch}), cumulative))
    bucket_tokens = {str(b): sum(m.n_world_tokens for m in metas if m.primary_bucket == b) for b in range(5)}
    raw_total = sum(bucket_tokens.values())
    summary = dict(total_steps=len(steps), raw_world_tokens=raw_total,
                   world_tokens=_distribution([s.train_world_target_tokens for s in steps]),
                   unique_documents=_distribution([s.unique_documents for s in steps]),
                   bucket_token_ratios={b: n / raw_total if raw_total else 0.0 for b, n in bucket_tokens.items()})
    plan = UpdatePlan(PLANNER_VERSION, stage, split, plan_seed, dataset_manifest_sha256,
                      target_batch_world_tokens, len(steps), len(metas), total,
                      sum(m.n_sup_tokens for m in metas), tuple(steps), summary, "")
    plan = replace(plan, plan_sha256=_digest(plan.to_dict()))
    plan._validate()
    return plan


def assign_step_windows_lpt(step_plan: StepPlan, window_meta_map: Mapping[str, WindowMeta],
                            world_size: int) -> list[list[str]]:
    _count("world_size", world_size, 1)
    rows = sorted((window_meta_map[wid] for wid in step_plan.window_ids),
                  key=lambda m: (-m.estimated_work_tokens, -m.n_world_tokens, m.window_id))
    ranks = [[] for _ in range(world_size)]
    loads = [(0, rank) for rank in range(world_size)]
    heapq.heapify(loads)
    for meta in rows:
        load, rank = heapq.heappop(loads)
        ranks[rank].append(meta.window_id)
        heapq.heappush(loads, (load + meta.estimated_work_tokens, rank))
    return ranks
