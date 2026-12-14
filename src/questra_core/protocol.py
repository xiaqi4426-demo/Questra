"""Token events, strict causal clocks, and the two contract compilation paths.

All coordinates are Python integer lists; callers choose tensor device/dtype.
EXTERNAL_LOAD writes World tokens without evaluating G. FORCE changes only mode.
EOS is a terminal prediction, never a content write or a subsequent decision cut.
"""
from bisect import bisect_left
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from itertools import accumulate
from typing import Iterable, Mapping

from questra_data.constants import (
    PLAIN_VOCAB_SIZE, V_DOC_SIZE, V_SELF_SIZE, CONTROL_TOKEN_IDS, NATURAL_FINISH_REASONS,
    WORLD_WINDOW_MAX_TOKENS, WORLD_WINDOW_MAX_TOKENS_DOC_END,
)

EOS_TOKEN_ID = CONTROL_TOKEN_IDS["endoftext"]
TO_SELF_TOKEN_ID = CONTROL_TOKEN_IDS["to_self"]
TO_WORLD_TOKEN_ID = CONTROL_TOKEN_IDS["to_world"]
RESERVED_START = 151671
TOTAL_VOCAB_SIZE = 151936
RESERVED_SIZE = TOTAL_VOCAB_SIZE - RESERVED_START


class OutputMode(IntEnum):
    WORLD = 0
    SELF = 1


class LossDomain(str, Enum):
    NONE = "none"
    WORLD_VDOC = "world_vdoc"
    SELF_VSELF = "self_vself"


class EventKind(str, Enum):
    WORLD_WRITE = "world_write"
    SELF_WRITE = "self_write"
    SWITCH_TO_SELF = "switch_to_self"
    SWITCH_TO_WORLD = "switch_to_world"
    FORCE_RETURN_WORLD = "force_return_world"
    EXTERNAL_LOAD = "external_load"


@dataclass(frozen=True)
class ProtocolEvent:
    kind: EventKind
    token_ids: tuple[int, ...] | list[int] = ()
    loss_domain: LossDomain | None = None


# Short name for event producers.
Event = ProtocolEvent


@dataclass(frozen=True)
class AutonomousInsertion:
    after_unit_id: int
    self_token_ids: tuple[int, ...] | list[int]
    exit_kind: str = "switch_to_world"


@dataclass(frozen=True)
class ExternalLoad:
    after_unit_id: int
    token_ids: tuple[int, ...] | list[int]


@dataclass
class CompiledSequence:
    token_ids: list[int] = field(default_factory=list)
    target_ids: list[int] = field(default_factory=list)
    target_m_sup: list[int] = field(default_factory=list)
    target_loss_domain: list[str] = field(default_factory=list)
    g_prev_id: list[int] = field(default_factory=list)
    mode: list[int] = field(default_factory=list)
    cut_clock: list[int] = field(default_factory=list)
    target_birth: list[int] = field(default_factory=list)
    gdn_delta_tau: list[int] = field(default_factory=list)
    world_token_ids: list[int] = field(default_factory=list)
    self_token_ids: list[int] = field(default_factory=list)
    world_birth: list[int] = field(default_factory=list)
    self_birth: list[int] = field(default_factory=list)
    self_world_end: list[int] = field(default_factory=list)
    g_world_end: list[int] = field(default_factory=list)
    g_self_end: list[int] = field(default_factory=list)
    world_pos: list[int] = field(default_factory=list)
    self_pos: list[int] = field(default_factory=list)
    sw_rope_pos: list[int] = field(default_factory=list)
    gw_rope_pos: list[int] = field(default_factory=list)
    gs_rope_pos: list[int] = field(default_factory=list)
    mod_self_index: list[int] = field(default_factory=list)
    raw_world_utf8_bytes: int = 0
    bpb_w_utf8_bytes: int = 0
    is_doc_end: bool = False
    events: tuple[ProtocolEvent, ...] = ()

    @property
    def input_ids(self):
        return self.g_prev_id

    @property
    def g_mode(self):
        return self.mode

    @property
    def w_pos(self):
        return self.world_pos

    @property
    def s_pos(self):
        return self.self_pos

    @property
    def n_world_tokens(self):
        return len(self.world_token_ids)

    @property
    def train_world_target_ids(self):
        return [y for y, dom in zip(self.target_ids, self.target_loss_domain)
                if dom == LossDomain.WORLD_VDOC]

    @property
    def train_world_target_tokens(self):
        return len(self.train_world_target_ids)

    def to_contract_summary(self):
        return dict(
            token_ids=self.token_ids, input_ids=self.input_ids, target_ids=self.target_ids,
            target_m_sup=self.target_m_sup, target_loss_domain=self.target_loss_domain,
            n_world_tokens=self.n_world_tokens,
            bpb_w_target_tokens=sum(y != EOS_TOKEN_ID for y in self.train_world_target_ids),
            # The v1 data contract records all raw bytes under this legacy key.
            bpb_w_utf8_bytes=self.raw_world_utf8_bytes,
            train_world_target_tokens=self.train_world_target_tokens,
            train_world_target_ids=self.train_world_target_ids, n_sup_tokens=sum(self.target_m_sup),
        )


def compile_model_events(events, config, *, is_doc_end=False):
    sequence = compile_events(events, is_doc_end=is_doc_end)
    # Core events use physical control IDs. Only miniature test configs remap.
    mapping = {EOS_TOKEN_ID: config.eos_token_id, TO_SELF_TOKEN_ID: config.to_self_token_id,
               TO_WORLD_TOKEN_ID: config.to_world_token_id}
    for name in ("token_ids", "target_ids", "g_prev_id"):
        setattr(sequence, name, [mapping.get(token, token) for token in getattr(sequence, name)])
    return sequence


def prediction_positions(events, *, is_doc_end=False):
    """Event coordinates of predictions; external loads have no G step."""
    started = False
    positions = []
    for i, event in enumerate(events):
        kind = EventKind(event.kind)
        if kind == EventKind.FORCE_RETURN_WORLD:
            continue
        if kind in (EventKind.SWITCH_TO_SELF, EventKind.SWITCH_TO_WORLD):
            positions.append((i, 0))
        else:
            for j, _ in enumerate(event.token_ids):
                if started and kind != EventKind.EXTERNAL_LOAD:
                    positions.append((i, j))
                started = True
    if is_doc_end:
        positions.append((len(events), 0))
    return positions


def unit_world_target_count(unit_idx, n_units, unit_len, is_doc_end):
    if not (0 <= unit_idx < n_units) or unit_len < 1:
        raise ValueError("nonempty unit and valid unit_idx required")
    return unit_len - int(unit_idx == 0) + int(unit_idx == n_units - 1 and is_doc_end)


def compile_events(events: Iterable[ProtocolEvent], *, is_doc_end=False, bpb_w_utf8_bytes=0):
    seq = CompiledSequence(is_doc_end=is_doc_end, bpb_w_utf8_bytes=bpb_w_utf8_bytes,
                           events=tuple(events))
    mode, clock = OutputMode.WORLD, 0
    last_real = last_world = None

    def predict(y, domain):
        seq.target_ids.append(y)
        seq.g_prev_id.append(last_world if mode == OutputMode.WORLD else last_real)
        seq.mode.append(int(mode))
        seq.cut_clock.append(clock)
        seq.target_birth.append(clock)
        seq.gdn_delta_tau.append(clock - seq.cut_clock[-2] if len(seq.cut_clock) > 1 else 0)
        seq.g_world_end.append(len(seq.world_token_ids))
        seq.g_self_end.append(len(seq.self_token_ids))
        seq.target_loss_domain.append(domain.value)
        seq.target_m_sup.append(int(domain != LossDomain.NONE))

    for event in seq.events:
        kind = EventKind(event.kind)
        ids = list(event.token_ids)
        if kind in (EventKind.SWITCH_TO_SELF, EventKind.SWITCH_TO_WORLD, EventKind.FORCE_RETURN_WORLD):
            if ids:
                raise ValueError("mode events must not carry content token_ids")
            if last_world is None:
                raise ValueError("first event must write a World token")
            if kind == EventKind.SWITCH_TO_SELF:
                if mode != OutputMode.WORLD:
                    raise ValueError("to_self requires WORLD mode")
                y, next_mode, default_domain = TO_SELF_TOKEN_ID, OutputMode.SELF, LossDomain.NONE
            else:
                if mode != OutputMode.SELF:
                    raise ValueError("return requires SELF mode")
                next_mode = OutputMode.WORLD
                if kind == EventKind.FORCE_RETURN_WORLD:
                    if last_real in (TO_SELF_TOKEN_ID, TO_WORLD_TOKEN_ID):
                        raise ValueError("forced return requires at least one Self content token")
                    mode = next_mode
                    continue
                y, default_domain = TO_WORLD_TOKEN_ID, LossDomain.SELF_VSELF
            predict(y, LossDomain(event.loss_domain) if event.loss_domain is not None else default_domain)
            seq.token_ids.append(y)
            clock, last_real, mode = clock + 1, y, next_mode
            continue
        is_self = kind == EventKind.SELF_WRITE
        external = kind == EventKind.EXTERNAL_LOAD
        if (is_self and mode != OutputMode.SELF) or (not is_self and mode != OutputMode.WORLD):
            raise ValueError("content stream differs from output mode")
        if not ids or any(type(y) is not int or not 0 <= y < PLAIN_VOCAB_SIZE for y in ids):
            raise ValueError("content requires nonempty plain token IDs")
        domain = LossDomain(event.loss_domain) if event.loss_domain is not None else (
            LossDomain.SELF_VSELF if is_self else LossDomain.WORLD_VDOC)
        for y in ids:
            if last_world is not None and not external:
                predict(y, domain)
            if is_self:
                seq.self_token_ids.append(y)
                seq.self_birth.append(clock)
                seq.self_world_end.append(len(seq.world_token_ids))
            else:
                seq.world_token_ids.append(y)
                seq.world_birth.append(clock)
                last_world = y
            seq.token_ids.append(y)
            clock, last_real = clock + 1, y
    if last_world is None or mode != OutputMode.WORLD:
        raise ValueError("trajectory must start with World content and finish in WORLD mode")
    if is_doc_end:
        predict(EOS_TOKEN_ID, LossDomain.WORLD_VDOC)
        seq.token_ids.append(EOS_TOKEN_ID)
    seq.world_pos = list(range(len(seq.world_birth)))
    seq.self_pos = list(range(len(seq.self_birth)))
    seq.sw_rope_pos = [end - 1 for end in seq.self_world_end]
    seq.gw_rope_pos = [end - 1 for end in seq.g_world_end]
    seq.gs_rope_pos = [end - 1 for end in seq.g_self_end]
    seq.mod_self_index = seq.gs_rope_pos.copy()
    validate_compiled_sequence(seq)
    return seq


def validate_compiled_sequence(seq):
    n = len(seq.target_ids)
    for name in ("g_prev_id", "mode", "cut_clock", "target_birth", "gdn_delta_tau", "g_world_end",
                 "g_self_end", "gw_rope_pos", "gs_rope_pos", "mod_self_index", "target_m_sup",
                 "target_loss_domain"):
        assert len(getattr(seq, name)) == n, name
    assert seq.world_birth and seq.world_birth[0] == 0
    assert seq.world_token_ids[0] == seq.token_ids[0]
    assert seq.n_world_tokens <= (WORLD_WINDOW_MAX_TOKENS_DOC_END if seq.is_doc_end else WORLD_WINDOW_MAX_TOKENS)
    assert len(seq.world_pos) == len(seq.world_birth) == len(seq.world_token_ids)
    assert len(seq.self_pos) == len(seq.self_birth) == len(seq.self_token_ids)
    assert seq.world_pos == list(range(seq.n_world_tokens))
    assert seq.self_pos == list(range(len(seq.self_birth)))
    assert len(seq.self_world_end) == len(seq.sw_rope_pos) == len(seq.self_birth)
    assert all(a < b for a, b in zip(seq.world_birth, seq.world_birth[1:]))
    assert all(a < b for a, b in zip(seq.self_birth, seq.self_birth[1:]))
    for s, end in enumerate(seq.self_world_end):
        assert 1 <= end <= seq.n_world_tokens
        assert end == bisect_left(seq.world_birth, seq.self_birth[s])
        assert seq.token_ids[seq.self_birth[s]] == seq.self_token_ids[s]
        assert seq.sw_rope_pos[s] == end - 1
    for t, cut in enumerate(seq.cut_clock):
        assert type(cut) is int and seq.target_birth[t] == cut
        assert cut >= 1 and (t == 0 or cut > seq.cut_clock[t - 1])
        assert seq.gdn_delta_tau[t] == (0 if t == 0 else cut - seq.cut_clock[t - 1])
        w, s = seq.g_world_end[t], seq.g_self_end[t]
        assert 1 <= w <= seq.n_world_tokens and 0 <= s <= len(seq.self_birth)
        assert w == bisect_left(seq.world_birth, cut)
        assert s == bisect_left(seq.self_birth, cut)
        assert seq.mode[t] in (OutputMode.WORLD, OutputMode.SELF)
        dom = LossDomain(seq.target_loss_domain[t])
        assert seq.target_m_sup[t] == int(dom != LossDomain.NONE)
        if dom == LossDomain.WORLD_VDOC:
            assert seq.mode[t] == OutputMode.WORLD and 0 <= seq.target_ids[t] < V_DOC_SIZE
        elif dom == LossDomain.SELF_VSELF:
            assert seq.mode[t] == OutputMode.SELF
            assert 0 <= seq.target_ids[t] < PLAIN_VOCAB_SIZE or seq.target_ids[t] == TO_WORLD_TOKEN_ID
        assert seq.gw_rope_pos[t] == w - 1
        assert seq.gs_rope_pos[t] == seq.mod_self_index[t] == s - 1
        if seq.mode[t] == OutputMode.WORLD:
            assert seq.g_prev_id[t] == seq.world_token_ids[w - 1] != TO_WORLD_TOKEN_ID
        else:
            assert seq.g_prev_id[t] == seq.token_ids[cut - 1]
        assert seq.target_ids[t] == seq.token_ids[cut]
    assert all(seq.token_ids[b] == y for b, y in zip(seq.world_birth, seq.world_token_ids))
    if n and seq.cut_clock[0] == 1:
        assert seq.g_prev_id[0] == seq.world_token_ids[0]
    if seq.is_doc_end:
        assert seq.target_ids[-1] == EOS_TOKEN_ID and seq.mode[-1] == OutputMode.WORLD
        assert EOS_TOKEN_ID not in seq.world_token_ids
    return None


def _units(units):
    result = [list(u["token_ids"]) if isinstance(u, Mapping) else list(u) for u in units]
    if not result or any(not ids for ids in result):
        raise ValueError("units must be nonempty")
    return result


def world_byte_counts(units):
    """Return raw and scored bytes. ID-only input has no byte denominator."""
    if not units or any(not isinstance(u, Mapping) or "utf8_bytes" not in u for u in units):
        return 0, 0
    total = sum(u["utf8_bytes"] for u in units)
    first = units[0]
    context = first["utf8_bytes"] if len(first["token_ids"]) == 1 else first.get("first_token_bytes")
    return total, total - context if context is not None else 0


def compile_autonomous_trajectory(units, *, is_doc_end, insertions, external_loads=None):
    raw_bytes, scored_bytes = world_byte_counts(units)
    units = _units(units)
    by_unit = {}
    for item in insertions:
        item = AutonomousInsertion(**item) if isinstance(item, Mapping) else item
        i = item.after_unit_id
        if not 0 <= i < len(units) - 1 or i in by_unit:
            raise ValueError("one insertion per nonterminal unit boundary")
        if item.exit_kind not in ("switch_to_world", "force_return_world"):
            raise ValueError("unknown exit_kind")
        if not item.self_token_ids and item.exit_kind != "switch_to_world":
            raise ValueError("m=0 requires a real to_world token")
        by_unit[i] = item
    loads = {}
    if isinstance(external_loads, Mapping):
        external_loads = [ExternalLoad(i, ids) for i, ids in external_loads.items()]
    for load in external_loads or ():
        load = ExternalLoad(**load) if isinstance(load, Mapping) else load
        if not 0 <= load.after_unit_id < len(units) - 1 or load.after_unit_id in loads:
            raise ValueError("external loads require unique nonterminal boundaries")
        loads[load.after_unit_id] = load.token_ids
    events = []
    for i, ids in enumerate(units):
        events.append(Event(EventKind.WORLD_WRITE, ids))
        if i in by_unit:
            item = by_unit[i]
            events.append(Event(EventKind.SWITCH_TO_SELF))
            if item.self_token_ids:
                events.append(Event(EventKind.SELF_WRITE, item.self_token_ids))
            events.append(Event(EventKind(item.exit_kind)))
        # Loads occur after any insertion at the same boundary, before the next unit.
        if i in loads:
            events.append(Event(EventKind.EXTERNAL_LOAD, loads[i]))
    seq = compile_events(events, is_doc_end=is_doc_end, bpb_w_utf8_bytes=scored_bytes)
    seq.raw_world_utf8_bytes = raw_bytes
    return seq


def compile_cold_start_window(window_row, demo_row=None):
    if demo_row is not None and demo_row["window_id"] != window_row["window_id"]:
        raise ValueError("demonstration window_id differs from document")
    units = _units(window_row["units"])
    insertions = {}
    for item in demo_row["insertions"] if demo_row else ():
        i = item["after_unit_id"]
        if i in insertions or not 0 <= i < len(units) - 1:
            raise ValueError("cold-start insertion requires a unique nonterminal boundary")
        if "finish_reason" in item and item["finish_reason"] not in NATURAL_FINISH_REASONS:
            raise ValueError("cold-start demonstrations must finish naturally")
        prefix, ids = item["unsupervised_prefix_tokens"], item["self_token_ids"]
        if not 0 <= prefix <= len(ids):
            raise ValueError("invalid unsupervised prefix")
        insertions[i] = item
    events = []
    for i, ids in enumerate(units):
        events.append(Event(EventKind.WORLD_WRITE, ids))
        if i not in insertions:
            continue
        item = insertions[i]
        events.append(Event(EventKind.SWITCH_TO_SELF))
        for j, y in enumerate(item["self_token_ids"]):
            events.append(Event(EventKind.SELF_WRITE, [y], LossDomain.NONE if j < item["unsupervised_prefix_tokens"]
                                else LossDomain.SELF_VSELF))
        events.append(Event(EventKind.SWITCH_TO_WORLD))
    seq = compile_events(events, is_doc_end=window_row["is_doc_end"])
    seq.raw_world_utf8_bytes, seq.bpb_w_utf8_bytes = world_byte_counts(window_row["units"])
    return seq


@dataclass(frozen=True)
class WindowFork:
    """A cut before main.events[event_index]. Only Self events are private."""
    event_index: int
    suffixes: tuple[tuple[ProtocolEvent, ...], ...]
    entered: bool
    selected: int | None


@dataclass
class PackedTargets:
    ids: list[int] = field(default_factory=list)
    rows: list[int] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)

    def add(self, seq, rows, *, policy=False):
        start = len(self.rows)
        for i, row in rows:
            active = (seq.mode[i] == OutputMode.SELF if policy
                      else seq.target_loss_domain[i] == LossDomain.WORLD_VDOC)
            if active:
                self.ids.append(seq.target_ids[i])
                self.rows.append(row)
        self.lengths.append(len(self.rows) - start)


@dataclass
class PackedWindow:
    """One physical W, then main S/G followed by local tails.

    S attention sees main[:prefix_end] and a local tail. g_self_end counts
    logical S positions, whereas mod_self_index addresses physical rows.
    Attention partitions and recurrence partitions need not coincide.
    """
    main: CompiledSequence
    self_token_ids: list[int]
    self_birth: list[int]
    self_pos: list[int]
    self_world_end: list[int]
    ss_prefix_end: list[int]
    g_prev_id: list[int]
    mode: list[int]
    cut_clock: list[int]
    gdn_delta_tau: list[int]
    g_world_end: list[int]
    g_self_end: list[int]
    gs_prefix_end: list[int]
    mod_self_index: list[int]
    g_offsets: list[int]
    s_offsets: list[int]
    world_cuts: list[int]
    world_offsets: list[int]
    segment_offsets: tuple[int, ...] = ()
    parents: tuple[int, ...] = ()
    start_g: list[int] = field(default_factory=list)
    # One World group for the initial span, then baseline and (if allowed)
    # selected continuation per cut. One policy group per candidate.
    world: PackedTargets = field(default_factory=PackedTargets)
    actions: PackedTargets = field(default_factory=PackedTargets)

    @property
    def target_g(self):
        return self.world.rows + self.actions.rows

    @property
    def target_ids(self):
        return self.world.ids + self.actions.ids

    @property
    def target_m_sup(self):
        return [1] * len(self.world.ids) + [0] * len(self.actions.ids)

    @property
    def target_m_pg(self):
        # Conditional Self actions. Bernoulli decisions are separate in start_g.
        return [0] * len(self.world.ids) + [1] * len(self.actions.ids)


def event_offsets(events):
    lengths = (len(e.token_ids) + int(e.kind in (EventKind.SWITCH_TO_SELF, EventKind.SWITCH_TO_WORLD))
               for e in events)
    return tuple(accumulate(lengths, initial=0))


def compile_packed_window(main: CompiledSequence, forks: tuple[WindowFork, ...], config):
    """Compile only local suffixes; never copy a cut's entire event history."""
    if not forks:
        return main
    n, ns = len(main.mode), len(main.self_birth)
    layout = PackedWindow(
        main=main, self_token_ids=main.self_token_ids.copy(), self_birth=main.self_birth.copy(),
        self_pos=main.self_pos.copy(), self_world_end=main.self_world_end.copy(),
        ss_prefix_end=list(range(1, ns + 1)), g_prev_id=main.g_prev_id.copy(), mode=main.mode.copy(),
        cut_clock=main.cut_clock.copy(), gdn_delta_tau=main.gdn_delta_tau.copy(),
        g_world_end=main.g_world_end.copy(), g_self_end=main.g_self_end.copy(),
        gs_prefix_end=main.g_self_end.copy(), mod_self_index=main.mod_self_index.copy(),
        g_offsets=[0, n], s_offsets=[0, 0], world_cuts=[0], world_offsets=[0])
    times = event_offsets(main.events)
    starts = [bisect_left(main.cut_clock, times[f.event_index]) for f in forks] + [n]
    layout.world.add(main, ((i, i) for i in range(starts[0])))
    # Only the ends of segments with children have to expose a state.
    links = {0: -1}

    def append(seq, lo, hi, parent, *, content=True):
        """Local sequences have a single World seed at clock zero."""
        base = len(layout.mode)
        tail = len(layout.self_birth)
        if content:
            layout.self_token_ids.extend(seq.self_token_ids)
            layout.self_birth.extend(clock - 1 + t for t in seq.self_birth)
            layout.self_pos.extend(s + p for p in seq.self_pos)
            layout.self_world_end.extend(w - 1 + end for end in seq.self_world_end)
            layout.ss_prefix_end.extend([s] * len(seq.self_birth))
        if hi > lo:
            links[base] = parent
        for i in range(lo, hi):
            t = clock - 1 + seq.cut_clock[i]
            m = seq.g_self_end[i]
            layout.g_prev_id.append(seq.g_prev_id[i])
            layout.mode.append(seq.mode[i])
            layout.cut_clock.append(t)
            layout.gdn_delta_tau.append(t - layout.cut_clock[parent] if parent >= 0 else 0)
            layout.g_world_end.append(w - 1 + seq.g_world_end[i])
            layout.g_self_end.append(s + m)
            layout.gs_prefix_end.append(s)
            layout.mod_self_index.append(tail + m - 1 if m else s - 1)
            parent = len(layout.mode) - 1
        layout.g_offsets.append(len(layout.mode))
        layout.s_offsets.append(len(layout.self_birth) - ns)
        layout.world_cuts.append(w)
        # Every W written after this cut (loads included) shifts by the
        # difference in real switch/content events between the two histories.
        shift = clock - 1 + seq.world_birth[1] - main.world_birth[w] if content and len(seq.world_birth) > 1 else 0
        layout.world_offsets.append(shift)
        return range(base, len(layout.mode))

    for j, fork in enumerate(forks):
        start, stop = starts[j:j + 2]
        if not fork.suffixes:
            layout.world.add(main, ((i, i) for i in range(start, stop)))
            continue
        clock = times[fork.event_index]
        w, s = bisect_left(main.world_birth, clock), bisect_left(main.self_birth, clock)
        seed = ProtocolEvent(EventKind.WORLD_WRITE, (main.world_token_ids[w - 1],))
        end = forks[j + 1].event_index if j + 1 < len(forks) else len(main.events)
        world = main.events[fork.event_index + (len(fork.suffixes[0]) if fork.entered else 0):end]
        terminal = main.is_doc_end and j + 1 == len(forks)
        actual = range(start, stop)
        if fork.entered:
            decision, first_self = start, start + 1
            base = compile_model_events((seed, *world), config, is_doc_end=terminal)
            # A load precedes the baseline prediction, so that path inherits
            # pre-decision C and the previous G clock, not the probe's C.
            shared = int(bool(base.cut_clock) and base.cut_clock[0] == 1)
            rows = append(base, shared, len(base.mode), start - 1 + shared)
            baseline = ([start] if shared else []) + list(rows)
            layout.world.add(base, enumerate(baseline))
            layout.world.add(main, ((i, i) for i in actual))
            layout.actions.add(main, ((i, i) for i in actual), policy=True)
        else:
            layout.world.add(main, ((i, i) for i in actual))
        for k in range(int(fork.entered), len(fork.suffixes)):
            selected = k == fork.selected
            seq = compile_model_events((seed, *fork.suffixes[k], *(world if selected else ())),
                                       config, is_doc_end=terminal and selected)
            if k == 0:
                shared = int(start < stop and main.cut_clock[start] == clock)
                head = append(seq, shared, 2, start - 1 + shared, content=False)
                decision, first_self = (start if shared else head[0]), head[-1]
            rows = append(seq, 2, len(seq.mode), first_self)
            layout.actions.add(seq, enumerate((first_self, *rows), 1), policy=True)
            if selected:
                layout.world.add(seq, enumerate(rows, 2))
        layout.start_g.append(decision)

    offsets = sorted({*links, *(parent + 1 for parent in links.values()), len(layout.mode)})
    layout.segment_offsets = tuple(offsets)
    layout.parents = tuple(links.get(i, i - 1) for i in offsets[:-1])
    return layout
