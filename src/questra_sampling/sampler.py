"""Bounded cut reservations, main-track progress and continuous Self slot refill."""
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import batched, chain
import math
from time import perf_counter
from typing import Literal

import torch

from questra_core.protocol import Event, EventKind, OutputMode
from .cache import Pool, Row
from .contract import (
    BoundaryScores, Candidate, Coordinates, ReadingBoundary, ReadingWindow,
    RolloutPolicy, RolloutResult, unit_ids,
)
from .engine import DecodeBatch, Engine


_MASK64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def coordinate_uniform(seed, counter):
    z = (seed + (counter + 1) * _GOLDEN) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z ^= z >> 31
    # The top midpoint rounds to 1 in IEEE FP64.
    return min(((z >> 11) + 0.5) * (2.0 ** -53), 1.0 - 2.0 ** -53)


def draw_self(logits, uniforms):
    """Independent FP64 exit and conditional-content draws; report full-support FP32 logq."""
    logp = logits.double().log_softmax(-1)
    mass = logp.exp()
    u = uniforms.to(device=logits.device, dtype=torch.float64)
    cdf = mass[:, :-1].cumsum(1)
    total = cdf[:, -1]
    # Keep the last conditional draw below the upper endpoint even when the
    # product rounds up. A trailing zero-mass token must never be selected.
    target = torch.minimum(u[:, 1] * total, torch.nextafter(total, torch.zeros_like(total)))
    token = torch.searchsorted(cdf, target[:, None], right=True).flatten()
    indices = torch.where(u[:, 0] < mass[:, -1], cdf.shape[1], token)
    return indices, logp.gather(1, indices[:, None]).flatten().float()


@dataclass
class _Track:
    source: dict
    row: Row
    units: tuple
    events: list
    initial_nll: float
    eos_nll: float = 0.
    boundaries: list = field(default_factory=list)
    scores: list = field(default_factory=list)


@dataclass
class _Group:
    track: _Track
    slot: int
    before: Row
    targets: tuple
    boundary: ReadingBoundary
    rows: list
    draws: list
    logq: list
    remaining: int


@dataclass
class _Job:
    group: _Group
    index: int
    row: Row
    seed: int
    script: tuple
    content: list = field(default_factory=list)
    logq: list = field(default_factory=list)

    @property
    def blocking(self):
        return self.index == 0 and self.group.boundary.entered_self


def _script(candidate, config, limit):
    tokens = candidate.content
    natural = candidate.exit_kind == "natural_to_world"
    if (any(type(t) is not int or not 0 <= t < config.plain_vocab_size for t in tokens)
            or not (len(tokens) < limit if natural else
                    candidate.exit_kind == "force_return_world" and 0 < len(tokens) <= limit)):
        raise ValueError("invalid prescribed Self action or exit")
    return (*tokens, config.plain_vocab_size) if natural else tokens


class _Queue:
    def __init__(self, model, sources, mode, policy):
        self.model = model
        self.policy = policy
        self.branched = mode == "branched"
        self.k = policy.K if self.branched else 1
        self.capacity = min(policy.max_groups, sum(len(r["units"]) - 1 for r in sources))
        self.free = deque(range(self.capacity))
        self.mains, self.siblings = deque(), deque()
        self.pending = deque()
        self.active = []
        self.graphs = {}
        self.graph_replays = 0
        self.scoring_seconds = 0.
        backend = policy.backend
        if backend == "auto":
            backend = "fast" if model.device.type == "cuda" else "reference"
        self.engine = Engine(model, backend)
        windows = [tuple(map(unit_ids, r["units"])) for r in sources]
        longest = max(sum(map(len, units)) + sum(map(len, source.get("external_loads", {}).values()))
                      for units, source in zip(windows, sources))
        self.pool = Pool(model, len(sources), self.capacity * self.k, longest,
                         policy.S_win_max, policy.M_max, frozen=self.capacity)
        self.tracks = [self._prefill(i, source, units)
                       for i, (source, units) in enumerate(zip(sources, windows))]

    def _prefill(self, i, source, units):
        row = self.pool.empty_row(i)
        loads = source.get("external_loads", {})
        world = tuple(chain.from_iterable((*u, *loads.get(i, ())) for i, u in enumerate(units)))
        if not units or not all(units) or any(not 0 <= t < self.model.config.plain_vocab_size for t in world):
            raise ValueError("expected nonempty units of plain World tokens")
        self.engine.preencode_world(self.pool, row, world)
        self.engine.commit_world(self.pool, row, world[:1])
        eos = source["is_doc_end"] and len(units) == 1
        targets = units[0][1:] + ((self.model.config.eos_token_id,) if eos else ())
        nll = self.engine.world(self.pool, [row], targets, commit=True)[0]
        track = _Track(source, row, units, [Event(EventKind.WORLD_WRITE, units[0])],
                       nll.sum().item(), nll[-1].item() if eos else 0.)
        if len(units) > 1:
            self.pending.append(track)
        return track

    def _copy_row(self, row, slot):
        self.pool.states[:, slot].copy_(self.pool.states[:, row.state_slot])
        return replace(row, state_slot=slot)

    def _admit(self, track):
        policy, row = self.policy, track.row
        i = len(track.boundaries)
        occurrence = track.source.get("window_occurrence", track.source["window_id"])
        key = (occurrence, i)
        rng = Coordinates(policy.run_seed, policy.phase, policy.step, occurrence, i)
        end = track.source["is_doc_end"] and i + 2 == len(track.units)
        targets = track.units[i+1] + ((self.model.config.eos_token_id,) if end else ())
        eligible = row.self_len + policy.M_max <= policy.S_win_max
        decision = ReadingBoundary(len(track.events), row.self_len, eligible, False, (), None, rng)
        track.boundaries.append(decision)
        if self.branched:
            track.scores.append(None)
        if not eligible:
            self._advance(track, decision, targets)
            return

        # Reserve the pre-decision C and all K post-G slots until the group scores.
        slot = self.free.popleft()
        first = len(self.tracks) + slot * self.k
        before = self._copy_row(row, len(self.tracks) + self.capacity * self.k + slot)
        h = self.engine.compute(self.pool, [row])
        logz, _, chosen, start, _ = self.model.compute_head_stats(
            h, targets[:1], validate=False, unbiased_start=policy.calibration,
            compute_dtype=torch.float32 if policy.calibration else None)
        if policy.calibration:
            decision = replace(decision, start_projection=start.item(), logz_doc=logz.item())
            start = start + self.model.b_to_self
        probability = (start - logz).sigmoid().item()
        override = policy.prescribed.get(key) if policy.prescribed is not None else None
        enter = override.enter if override else coordinate_uniform(rng.seed("enter"), 0) < probability
        selected = None
        if self.branched:
            selected = 0 if enter else int(torch.randint(self.k, (),
                generator=torch.Generator().manual_seed(rng.seed("complement_choice"))))
        decision = replace(decision, entered_self=enter, selected_idx=selected, p_start=probability)
        track.boundaries[i] = decision
        count = self.k if self.branched or enter else 0
        if override and len(override.candidates) != count:
            raise ValueError(f"{key}: expected {count} prescribed candidates")
        group = _Group(track, slot, before, targets, decision, [], [None]*count, [0.]*count, count)
        for k in range(count):
            fork = self._copy_row(row, first + k)
            self.engine.switch(fork, True)
            script = _script(override.candidates[k], self.model.config, policy.M_max) if override else ()
            job = _Job(group, k, fork, rng.seed("self", k + 1), script)
            if job.blocking:
                self.mains.append(job)  # Writes directly to the main S range.
            else:
                fork.tail_slot = slot * self.k + k
                self.siblings.append(job)
            group.rows.append(fork)
        if not enter:
            # The decision G already predicted the first token. Only the later
            # equal-layout baseline will recompute it from the frozen pre-G state.
            if track.source.get("external_loads", {}).get(i):
                # A probe before an external load is not a committed G step.
                track.row = self._copy_row(before, row.window)
                self._advance(track, decision, targets)
            else:
                self.engine.commit_world(self.pool, row, targets[:1])
                self._advance(track, decision, targets[1:], first_nll=(logz - chosen).item())
            if not count:
                self.free.append(slot)

    def _advance(self, track, decision, targets, first_nll=0.):
        i = decision.rng.cut
        row = track.row
        if decision.main is not None:
            track.events.extend(decision.main.events)
        load = track.source.get("external_loads", {}).get(i)
        if load:
            track.events.append(Event(EventKind.EXTERNAL_LOAD, tuple(load)))
            self.engine.commit_world(self.pool, row, load)
        if (decision.main and decision.main.content
                and (decision.rng.window_occurrence, i) in self.policy.slices):
            off = self.engine.world(self.pool, [row], targets, disable_self=True)
            decision = replace(decision, disabled_nll=off.sum().item())
        terms = self.engine.world(self.pool, [row], targets, commit=True)[0]
        total = first_nll + terms.sum().item()
        track.events.append(Event(EventKind.WORLD_WRITE, track.units[i+1]))
        track.boundaries[i] = replace(decision, main_nll=total)
        if i + 2 < len(track.units):
            self.pending.append(track)
        elif track.source["is_doc_end"]:
            track.eos_nll = terms[-1].item()
        if self.branched and not decision.can_add_self:
            track.scores[i] = BoundaryScores(total, (), 0., len(targets), main_eos_nll=track.eos_nll)

    def _finish(self, job, completed):
        group, row = job.group, job.row
        candidate = Candidate(tuple(job.content), "natural_to_world" if
                              row.prev_id == self.model.config.to_world_token_id else "force_return_world")
        group.draws[job.index] = candidate
        group.logq[job.index] = math.fsum(job.logq)
        if job.blocking:
            track = group.track
            track.row = self._copy_row(row, row.window)
            self._advance(track, replace(group.boundary, main=candidate), group.targets)
        group.remaining -= 1
        if not group.remaining:
            if self.branched:
                completed.append(group)
            else:
                self.free.append(group.slot)

    def _score(self, groups):
        started = perf_counter()
        layouts = []
        for group in groups:
            rows = [group.before, *group.rows]
            load = group.track.source.get("external_loads", {}).get(group.boundary.rng.cut)
            if load:
                # The physical W keys are shared. Each fork reveals the load on its own clock.
                rows = [replace(r, clock=r.clock + len(load), world_len=r.world_len + len(load),
                                last_world_id=load[-1], load_len=len(load)) for r in rows]
            layouts.append((rows, group.targets))
        for group, terms in zip(groups, self.engine.score_groups(self.pool, layouts), strict=True):
            i, track = group.boundary.rng.cut, group.track
            b = track.boundaries[i]
            base, *values = terms.sum(1).tolist()
            end = track.source["is_doc_end"] and i + 2 == len(track.units)
            eos = terms[int(b.entered_self), -1].item() if end else 0.
            track.scores[i] = BoundaryScores(base, tuple(values), b.p_start, len(group.targets),
                                              tuple(group.logq), eos)
            track.boundaries[i] = replace(b, candidates=tuple(group.draws))
            self.free.append(group.slot)
        self.scoring_seconds += perf_counter() - started

    def _tick(self):
        rows = [job.row for job in self.active]
        h = self.engine.compute(self.pool, rows)
        writers, content = [], []
        for job, hidden in zip(self.active, h.split(1)):
            # A fixed one-row projection keeps reference draws identical after refills.
            plain, leave = self.model.self_logits(hidden)
            logits = torch.cat((plain, leave), dim=1)
            if job.script:
                token = job.script[len(job.content)]
                q = logits.double().log_softmax(1)[0, token].float().item()
            else:
                start = 2 * len(job.content)
                u = [[coordinate_uniform(job.seed, start + t) for t in range(2)]]
                ids, logq = draw_self(logits, torch.tensor(u, dtype=torch.float64))
                token, q = ids.item(), logq.item()
            job.logq.append(q)
            if token == self.model.config.plain_vocab_size:
                self.engine.switch(job.row, False)
            else:
                job.content.append(token)
                writers.append(job.row)
                content.append(token)
                if len(job.content) == (len(job.script) or self.policy.M_max):
                    job.row.mode = OutputMode.WORLD
        if writers:
            self.engine.append_self(self.pool, writers, content)

    def _device_batch(self):
        width = 1 << (len(self.active) - 1).bit_length()
        if width not in self.graphs:
            batch = DecodeBatch.allocate(self.pool, width)
            batch.reset()
            graph = None
            if self.policy.decode_cuda_graph:
                with torch.cuda.device(self.model.device):
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        self.engine.decode_tick(self.pool, batch)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        self.engine.decode_tick(self.pool, batch)
            self.graphs[width] = batch, graph
        return self.graphs[width]

    def _device_ticks(self, previous, live):
        """Compact live lanes on device. Physical KV and recurrent slots never move."""
        from .kernels import world_groups

        batch, graph = self._device_batch()
        device = self.model.device
        offset = len(live)
        if live:
            indices = self.model.ints(live)
            for name in ("meta", "top", "script", "seeds", "output"):
                dst, src = getattr(batch, name), getattr(previous, name)
                dst[:offset].copy_(src.index_select(0, indices))
        count = len(self.active)
        batch.meta[count:].zero_()
        batch.meta[count:, batch.SLOT] = -1
        new = self.active[offset:]
        if new:
            metadata, scripts = [], []
            for job in new:
                r = job.row
                wb, wn, _, _ = self.pool.ranges(r, False)
                s = self.pool.ranges(r, True)
                metadata.append((wb, wn, *s, r.clock, r.prev_id, r.last_world_id, r.last_g_clock,
                                 r.mode, r.state_slot, 0, 0, len(job.script) or self.policy.M_max,
                                 r.tail_slot is not None))
                scripts.append([*job.script, *([-1] * (self.policy.M_max - len(job.script)))])
            dst = slice(offset, count)
            batch.meta[dst] = torch.tensor(metadata, dtype=torch.int32, device=device)
            batch.top[dst] = torch.stack([j.row.self_top for j in new])
            batch.seeds[dst] = self.model.ints([j.seed for j in new])
            batch.script[dst] = torch.tensor(scripts, dtype=torch.int32, device=device)
        groups = world_groups([self.pool.ranges(j.row, False)[0] for j in self.active], batch.groups.size(1))
        batch.groups.fill_(-1)
        batch.groups[:len(groups)] = torch.tensor(groups, dtype=torch.int32, device=device)
        for _ in range(min(8, self.policy.M_max)):
            if graph is None:
                self.engine.decode_tick(self.pool, batch)
            else:
                graph.replay()
                self.graph_replays += 1
        status = batch.meta[:count, batch.SLOT:batch.STEP+1].tolist()
        done = [i for i, (slot, _) in enumerate(status) if slot < 0]
        if done:
            traces = batch.output.index_select(0, self.model.ints(done)).cpu()
            for i, trace in zip(done, traces):
                job, steps = self.active[i], status[i][1]
                row = job.row
                tokens, _, job.logq = trace[:steps].T.tolist()
                row.prev_id = int(tokens[-1])
                n = steps - int(row.prev_id == self.model.config.to_world_token_id)
                job.content = list(map(int, tokens[:n]))
                row.mode = OutputMode.WORLD
                row.clock += steps
                row.last_g_clock = row.clock - 1
                row.self_top = batch.top[i].clone()
                if row.tail_slot is None:
                    row.self_len += n
                else:
                    row.tail_len += n
        return batch

    def run(self):
        batch, live = None, []
        while self.pending or self.mains or self.siblings or self.active:
            # Give each unblocked window one chance before filling the idle decode lanes.
            for _ in range(min(len(self.pending), len(self.free))):
                self._admit(self.pending.popleft())
            while len(self.active) < self.policy.max_active and (self.mains or self.siblings):
                self.active.append((self.mains or self.siblings).popleft())
            if not self.active:
                continue
            if self.engine.workspace:
                batch = self._device_ticks(batch, live)
            else:
                self._tick()
            live, completed = [], []
            for i, job in enumerate(self.active):
                if job.row.mode == OutputMode.SELF:
                    live.append(i)
                else:
                    self._finish(job, completed)
            self.active = [self.active[i] for i in live]
            if completed:
                self._score(completed)
        return [ReadingWindow(t.source, tuple(t.boundaries), tuple(t.events), self.policy.weight_version,
                              tuple(t.scores), t.initial_nll, t.eos_nll) for t in self.tracks]


@torch.no_grad()
def rollout(model, windows, mode: Literal["main_only", "branched"], policy: RolloutPolicy):
    if mode not in ("branched", "main_only"):
        raise ValueError("expected branched or main_only rollout")
    started = perf_counter()
    # Group only the windows already assigned to this rank. Restore caller order
    # for replay so changing wave capacity cannot change gradient accumulation order.
    rows = list(windows)
    order = range(len(rows))
    if mode == "branched":
        def length(i):
            row = rows[i]
            return row["n_world_tokens"] if "n_world_tokens" in row else sum(
                len(unit_ids(unit)) for unit in row["units"])
        order = sorted(order, key=length)
    result, scoring, replays = [None] * len(rows), 0., 0
    with model.step_weight_cache(), torch.autocast(model.device.type, enabled=False):
        for indices in batched(order, min(4, policy.max_groups)):
            queue = _Queue(model, [rows[i] for i in indices], mode, policy)
            try:
                for i, window in zip(indices, queue.run(), strict=True):
                    result[i] = window
                scoring += queue.scoring_seconds
                replays += queue.graph_replays
            finally:
                queue.graphs.clear()
                del queue
    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
    return RolloutResult(tuple(result), perf_counter() - started - scoring, scoring, replays)
