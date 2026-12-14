"""Close ordering keeps slow rank-zero publication ahead of group destruction."""
from types import SimpleNamespace

import pytest

from questra_training.trainer import Trainer


@pytest.mark.parametrize('owns,suppress,expected', [
    (False, False, ['barrier', 'destroy']),
    (False, True, ['platform', 'barrier', 'destroy']),
    (True, False, ['platform', 'barrier', 'destroy']),
])
def test_trainer_closes_platform_before_group_and_preserves_external_normal_context(monkeypatch, owns, suppress, expected):
    import questra_training.trainer as module
    events = []
    adapter = SimpleNamespace(close=lambda **kw: events.append('platform'))
    trainer = Trainer.__new__(Trainer)
    trainer.__dict__.update(rank=0, platform=adapter, _owns_platform=owns, _owns_group=True,
        _download_root=None, distributed=True, process_group=None)
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: True)
    monkeypatch.setattr(module.dist, 'barrier', lambda **kw: events.append('barrier'))
    monkeypatch.setattr(module.dist, 'destroy_process_group', lambda: events.append('destroy'))
    trainer.close(suppress_errors=suppress)
    assert events == expected
    assert trainer.platform is (None if owns else adapter)


def test_broken_cleanup_collective_still_destroys_group(monkeypatch):
    import questra_training.trainer as module
    events = []
    trainer = Trainer.__new__(Trainer)
    trainer.__dict__.update(rank=1, platform=None, _owns_platform=False, _owns_group=True,
        _download_root=None, distributed=True, process_group=None)
    monkeypatch.setattr(module.dist, 'is_initialized', lambda: True)
    def broken(**kw):
        raise RuntimeError('transport broken')
    monkeypatch.setattr(module.dist, 'barrier', broken)
    monkeypatch.setattr(module.dist, 'destroy_process_group', lambda: events.append('destroy'))
    trainer.close(suppress_errors=True)
    assert events == ['destroy']
