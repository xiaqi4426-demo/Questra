"""Whole-window sampling, replay, policy gradients and the shared update entry."""
from dataclasses import replace
import pytest
import torch

from questra_core.init_route_a import clone_with_open_gates
from questra_sampling import Candidate, PrescribedAction, RolloutPolicy
from questra_evaluation.oracle import score_reading_window
from questra_training.autonomous import backward_reading_window_packed
from questra_training.trainer import Trainer
from test_model_and_init import make_model


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def row(wid='one', units=None):
    return dict(document_id='doc', window_id=wid, is_doc_end=True,
                units=units or [[1, 2], [3, 4], [5]])


@pytest.mark.parametrize('benefit', [1., -1.])
def test_signed_reward_and_rloo_change_policy(benefit):
    from mixed_window_fixture import mixed_window
    model = clone_with_open_gates(make_model(num_hidden_layers=2, plain_vocab_size=19))
    window = mixed_window(True)
    scores = score_reading_window(model, window, backend='reference')
    scores = [replace(s, candidate_nll=tuple(s.baseline_nll - s.target_count * benefit
                                             for _ in s.candidate_nll)) for s in scores]
    backward_reading_window_packed(model, window, scores, denominator=13, backend='reference')
    assert model.b_to_self.grad.item() * benefit < 0


def test_native_and_prescribed_share_update_and_global_denominator(monkeypatch):
    from questra_evaluation.oracle import backward_reading_window_recompute
    import copy
    model = clone_with_open_gates(make_model(num_hidden_layers=2))
    reference = copy.deepcopy(model)
    candidates = (Candidate((6,), 'force_return_world'), Candidate((), 'natural_to_world'))
    policy = RolloutPolicy('baseline', 2, 1, 1, 42, backend='reference',
        prescribed={('one', 0): PrescribedAction(True, candidates)})
    units = [dict(token_ids=[1, 2], utf8_bytes=4, first_token_bytes=1),
             dict(token_ids=[3, 4], utf8_bytes=3), dict(token_ids=[5], utf8_bytes=1)]
    rows = [row(units=units), row('single', [dict(token_ids=[2], utf8_bytes=1)])]
    with Trainer.for_windows(model, rows, policy=policy, steps=2) as trainer:
        calls = []
        update = trainer.optimizer.step
        def observe():
            calls.append(tuple(p.grad is not None for p in model.parameters()))
            return update()
        monkeypatch.setattr(trainer.optimizer, 'step', observe)
        metrics = trainer.step()
        assert len(calls) == 1 and metrics['world_target_count'] == metrics['sup_target_count'] == 6
        assert metrics['scoring_seconds'] >= 0 and metrics['prefill_generate_seconds'] >= 0
        assert metrics['replay_backward_update_seconds'] > 0
        assert metrics['diagnostics/budget_masked_boundaries'] == 1
        non_eos = 0.
        for window in trainer.last_rollout.windows:
            expected = score_reading_window(reference, window, backend='reference')
            for actual, want in zip(window.scores, expected, strict=True):
                assert actual.baseline_nll == pytest.approx(want.baseline_nll, abs=2e-5)
                assert actual.candidate_nll == pytest.approx(want.candidate_nll, abs=2e-5)
            result = backward_reading_window_recompute(reference, window, expected, denominator=6, backend='reference')
            non_eos += result.world_non_eos_nll_sum.item()
        assert metrics['bpb_w_utf8_bytes'] == 7
        assert metrics['bpb_w_nll_sum'] == pytest.approx(non_eos, abs=2e-5)
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        for (name, p), other in zip(model.named_parameters(), reference.parameters()):
            assert (p.grad is None) == (other.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(p.grad, other.grad, atol=3e-6, rtol=3e-4, msg=name)
        trainer.step()
        assert len(calls) == 2 and trainer.completed_steps == 2
        assert trainer.last_rollout.windows[0].weight_version == 'baseline/step-1'


def test_rloo_update_increases_preferred_candidate_relative_probability():
    from questra_sampling import rollout
    from questra_training.autonomous import compile_reading_window
    from questra_training.loss_and_metrics import packed_window_objective

    model = make_model(num_hidden_layers=2)
    choices = tuple(Candidate((t,), 'natural_to_world') for t in (6, 7))
    policy = RolloutPolicy('v', 2, 2, 4, 42, prescribed={('one', 0): PrescribedAction(True, choices)})
    w, = rollout(model, [row(units=[[1], [2]])], 'branched', policy).windows
    score, = w.scores
    score = replace(score, candidate_nll=(score.baseline_nll - 1., score.baseline_nll + 1.))
    layout = compile_reading_window(model, w)
    before = model.forward_packed(layout)
    _, _, act = packed_window_objective(layout, before, [score])
    act.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-.001)
        after = model.forward_packed(layout)
        assert after.logq[0] - after.logq[1] > before.logq[0] - before.logq[1]
