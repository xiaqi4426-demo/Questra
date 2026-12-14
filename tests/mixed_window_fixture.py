"""Portable mixed-branch reading-window fixture shared by sampler and training tests."""
from questra_core.protocol import EventKind as E, ProtocolEvent as Event
from questra_sampling import Candidate, Coordinates, ReadingBoundary, ReadingWindow


def mixed_window(is_doc_end):
    units = tuple(dict(token_ids=(2*i+1, 2*i+2), utf8_bytes=3) for i in range(6))
    row = dict(window_id='mixed', document_id='mixed', units=units, is_doc_end=is_doc_end)
    prefix = (Event(E.EXTERNAL_LOAD, (2,)), Event(E.WORLD_WRITE, units[0]['token_ids']))
    tails = (Candidate((), 'natural_to_world'), Candidate((13,), 'natural_to_world'),
             Candidate((14, 15), 'natural_to_world'), Candidate((16, 17, 18), 'force_return_world'))
    boundaries, used = [], 0
    for i in range(5):
        enters, allowed = i in (1, 3), i < 4
        chosen = tails[1] if i == 1 else tails[3]
        candidates = ((chosen, *(tail for tail in tails if tail != chosen)) if enters
                      else tails if allowed else ())
        selected = (0 if enters else 2) if allowed else None
        boundaries.append(ReadingBoundary(len(prefix), used, allowed, enters, candidates, selected,
            Coordinates(0, 'fixture', 0, 'mixed', i), chosen if enters else None))
        ids = units[i + 1]['token_ids']
        if i in (0, 1, 4):
            world = (Event(E.EXTERNAL_LOAD, (12,) * (i + 1)), Event(E.WORLD_WRITE, ids))
        elif i == 2:
            world = (Event(E.WORLD_WRITE, ids[:1]), Event(E.EXTERNAL_LOAD, (12,)), Event(E.WORLD_WRITE, ids[1:]))
        else:
            world = (Event(E.WORLD_WRITE, ids),)
        prefix = (*prefix, *(chosen.events if enters else ()), *world)
        used += len(chosen.content) if enters else 0
    return ReadingWindow(row, tuple(boundaries), prefix, 'fixed', ())
