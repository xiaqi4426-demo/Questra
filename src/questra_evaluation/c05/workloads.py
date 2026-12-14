"""Portable fixed events and legal full-text A/B shapes (no sampling bias edits)."""
import json
from pathlib import Path

from questra_core.protocol import EventKind, ProtocolEvent, compile_events
from questra_sampling import Candidate, PrescribedAction, unit_ids

FIXTURES = Path(__file__).resolve().parents[3] / 'tests/fixtures/c05'


def fixed_cases(path=None):
    data = json.loads(Path(path or FIXTURES / 'fixed_cases.json').read_text())
    for case in data['cases']:
        case = dict(case)
        case['events'] = tuple(ProtocolEvent(EventKind(e['kind']),
            tuple(e.get('token_ids', ())) * e.get('repeat', 1)) for e in case['events'])
        yield case


def extreme_row(shape, *, world_tokens=8192, boundaries=43, window_id=None):
    """8192 World tokens use a continuation window, so EOS cannot overflow Core.

    Shape selects main events in fixed_extreme; the text itself is identical.
    """
    if shape not in ('A', 'B') or not 0 < boundaries < world_tokens:
        raise ValueError('shape A/B and 0 < boundaries < world_tokens required')
    lengths = [world_tokens // (boundaries + 1) + int(i < world_tokens % (boundaries + 1))
               for i in range(boundaries + 1)]
    return dict(document_id=f'synthetic-{shape}', window_id=window_id or f'shape-{shape}',
        is_doc_end=False, units=[[(i % 11) + 1] * n for i, n in enumerate(lengths)],
        shape=shape, synthetic=True)


def fixed_extreme(shape, *, K, M_max, S_win_max, world_tokens=8192, boundaries=43,
                  window_id=None):
    """A writes full tails until capped. B reads with K full counterfactuals."""
    row = extreme_row(shape, world_tokens=world_tokens, boundaries=boundaries, window_id=window_id)
    row['document_id'] = row['window_id']
    candidates = tuple(Candidate(tuple((k + t) % 11 + 1 for t in range(M_max)),
                                 'force_return_world') for k in range(K))
    allowed_cuts = min(boundaries, S_win_max // M_max) if shape == 'A' else boundaries
    if M_max > S_win_max:
        allowed_cuts = 0
    actions = {(row['window_id'], cut): PrescribedAction(shape == 'A', candidates)
               for cut in range(allowed_cuts)}
    return row, actions


def valid_world_targets(row):
    events = [ProtocolEvent(EventKind.WORLD_WRITE, unit_ids(u)) for u in row['units']]
    return compile_events(events, is_doc_end=row['is_doc_end']).train_world_target_tokens
