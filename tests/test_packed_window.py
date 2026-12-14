"""Fixed histories, independent token/branch replay, and optimizer-state parity."""
import copy
from dataclasses import replace
from itertools import accumulate, pairwise

import pytest
import torch

from questra_core.init_route_a import clone_with_open_gates
from questra_core.ops import gdn
from questra_core.protocol import (
    CompiledSequence, EventKind, LossDomain, OutputMode, compile_model_events,
)
from questra_evaluation.c05.workloads import fixed_extreme
from questra_sampling import ReadingWindow, RolloutPolicy, rollout, Coordinates, ReadingBoundary
from questra_training.autonomous import backward_reading_window_packed, compile_reading_window
from questra_training.loss_and_metrics import packed_window_objective
from questra_evaluation.oracle import backward_reading_window_recompute, score_reading_window
from test_c05_autonomous import cpu_threads
from mixed_window_fixture import mixed_window
from test_model_and_init import make_model
from test_state_machine import replay


def model_for_window(*, num_hidden_layers=3, **kwargs):
    # The mixed fixture has plain content up to ID 18.
    model = clone_with_open_gates(make_model(num_hidden_layers=num_hidden_layers, plain_vocab_size=19,
                                             head_chunk_size=7, **kwargs))
    rng = torch.Generator().manual_seed(812)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if 'event_bias' in name or 'kappa' in name or name in ('e_pred', 'e_mode'):
                p.normal_(0, .08, generator=rng)
        model.b_to_self.fill_(.2)
        model.b_to_world.fill_(.4)
    return model


def slices(lengths):
    return [slice(a, b) for a, b in pairwise(accumulate(lengths, initial=0))]


def logits(model, h):
    switch = (h @ model.vocab_switch.T).float() + torch.stack((model.b_to_self, model.b_to_world))
    return torch.cat((model.compute_vdoc_logits(h), switch), dim=1)


@torch.no_grad()
def compare_rows(model, window, layout, out, scores):
    """Assign every packed row by its event history, including non-main probes."""
    actual = logits(model, out.g_hidden)
    seen = set()

    def compare(rows, reference):
        seen.update(rows)
        torch.testing.assert_close(actual[rows], logits(model, reference), atol=4e-6, rtol=2e-5)

    hidden, _, _ = replay(model, layout.main)
    compare(list(range(len(hidden))), hidden)
    world_groups = iter(slices(layout.world.lengths))
    next(world_groups)
    action_groups = iter(slices(layout.actions.lengths))
    starts = iter(layout.start_g)
    expected_logq = []
    for i, (boundary, score) in enumerate(zip(window.boundaries, scores)):
        prefix = window.main_events[:boundary.parent]
        initial = len(compile_model_events(prefix, model.config).mode)
        tail = len(prefix) + (len(boundary.suffixes[0]) if boundary.entered_self else 0)
        stop = window.boundaries[i + 1].parent if i + 1 < len(window.boundaries) else len(window.main_events)
        world = window.main_events[tail:stop]
        terminal = window.row['is_doc_end'] and boundary is window.boundaries[-1]
        baseline = next(world_groups)
        if not boundary.suffixes:
            continue
        chosen = next(world_groups)
        decision = next(starts)
        first_rows = []
        for k, suffix in enumerate(((), *boundary.suffixes)):
            seq = compile_model_events((*prefix, *suffix, *world), model.config, is_doc_end=terminal)
            h, _, _ = replay(model, seq)
            count = score.target_count
            z = logits(model, h)
            nll = torch.nn.functional.cross_entropy(z[-count:, :model.config.v_doc_size],
                      torch.tensor(seq.target_ids[-count:]), reduction='sum')
            if k == 0:
                base = nll
                compare(layout.world.rows[baseline], h[-count:])
                torch.testing.assert_close(out.world_nll[baseline].sum(), base)
                continue
            delta = (base - nll) / count
            assert delta.item() == pytest.approx(score.delta[k - 1], abs=2e-6)
            if k - 1 == boundary.selected_idx:
                compare(layout.world.rows[chosen], h[-count:])
                torch.testing.assert_close(out.world_nll[chosen].sum(), nll)
                actual_delta = (out.world_nll[baseline].sum() - out.world_nll[chosen].sum()) / count
                torch.testing.assert_close(actual_delta, delta, atol=2e-6, rtol=0)
            compare([decision], h[initial:initial + 1])
            assert out.p_start[decision].item() == pytest.approx(score.p_start, abs=2e-7)
            group = next(action_groups)
            rows = layout.actions.rows[group]
            first_rows.append(rows[0])
            compare(rows, h[initial + 1:-count])
            y = torch.tensor(seq.target_ids[initial + 1:-count])
            assert y.tolist() == layout.actions.ids[group]
            self_z = z[initial + 1:-count]
            legal = torch.cat((self_z[:, :model.config.plain_vocab_size], self_z[:, -1:]), dim=-1)
            expected_logq.append((self_z.gather(1, y[:, None]).flatten() - legal.logsumexp(-1)).sum())
        assert len(set(first_rows)) == 1
        assert (decision == layout.world.rows[baseline][0]) == (world[0].kind != EventKind.EXTERNAL_LOAD)
    assert seen == set(range(len(actual)))
    torch.testing.assert_close(out.logq, torch.stack(expected_logq), atol=3e-6, rtol=2e-6)


@pytest.mark.parametrize('checkpointing', [False, True])
def test_two_steps_against_full_recomputation(checkpointing, record_property):
    model = model_for_window()
    reference = copy.deepcopy(model)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.0005, betas=(.9, .95), weight_decay=.1)
                  for m in (model, reference)]
    window = mixed_window(True)
    layout = compile_reading_window(model, window)
    assert min(layout.world_offsets) < 0 < max(layout.world_offsets)
    assert all(a + b == 1 for a, b in zip(layout.target_m_sup, layout.target_m_pg))
    assert all((layout.mode[row] == OutputMode.SELF) == pg
               for row, pg in zip(layout.target_g, layout.target_m_pg))
    maxima = dict(grad=0., weight=0., exp_avg=0., exp_avg_sq=0.)
    for step in range(2):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        scores = score_reading_window(reference, window, backend='reference')
        with model.step_weight_cache():
            out = model.forward_packed(layout, backend='reference',
                                       gradient_checkpointing=checkpointing, token_chunk_size=5)
            compare_rows(reference, window, layout, out, scores)
            # A recorded behavior probability can differ from the replay probability.
            scores = [replace(s, p_start=.3) for s in scores]
            total, pred, act = packed_window_objective(layout, out, scores, lambda_act=.7)
            (total / 13).backward()
        expected = backward_reading_window_recompute(reference, window, scores, denominator=13,
                        lambda_act=.7, backend='reference', gradient_checkpointing=False)
        for got, want in ((total, expected.total_loss_sum), (pred, expected.pred_loss_sum),
                          (act, expected.act_loss_sum)):
            torch.testing.assert_close(got, want, atol=6e-6, rtol=2e-6)
        for (name, p), other in zip(model.named_parameters(), reference.parameters()):
            assert (p.grad is None) == (other.grad is None), name
            if p.grad is not None:
                torch.testing.assert_close(p.grad, other.grad, atol=2e-6, rtol=3e-4, msg=name)
                maxima['grad'] = max(maxima['grad'], (p.grad - other.grad).abs().max().item())
        for opt in optimizers:
            opt.step()
        for (name, p), other in zip(model.named_parameters(), reference.parameters()):
            actual, wanted = optimizers[0].state.get(p), optimizers[1].state.get(other)
            assert (actual is None) == (wanted is None) == (p.grad is None), name
            torch.testing.assert_close(p, other, atol=3e-6, rtol=3e-4, msg=name)
            maxima['weight'] = max(maxima['weight'], (p.detach() - other.detach()).abs().max().item())
            if actual is not None:
                assert actual['step'] == wanted['step'] == step + 1
                for key in ('exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(actual[key], wanted[key], atol=3e-7, rtol=3e-4, msg=name)
                    maxima[key] = max(maxima[key], (actual[key] - wanted[key]).abs().max().item())
    for key, value in maxima.items():
        record_property('max_abs_' + key, value)
    print('checkpointing', checkpointing, 'max absolute errors', maxima)


@pytest.mark.parametrize('siblings', [False, True])
def test_tail_losses_reach_old_content_and_fork_states(monkeypatch, siblings):
    # Keep the actual H_S^27 depth in the late-World test.
    model = model_for_window(num_hidden_layers=3 if siblings else 28)
    layout = compile_reading_window(model, mixed_window(True))
    # The third cut has an earlier Self write and two later main units.
    decision = layout.start_g[2]
    w = layout.g_world_end[decision]
    states = []
    recurrence = gdn.gated_delta_net_recurrence

    def capture(*args, **kwargs):
        y, final = recurrence(*args, **kwargs)
        if final is not None:
            final.retain_grad()
            states.append(final)
        return y, final

    monkeypatch.setattr(gdn, 'gated_delta_net_recurrence', capture)
    out = model.forward_packed(layout, backend='reference')
    k, v = out.self_kv[-1]
    wk, wv = out.world_kv[-1]
    for tensor in (k, v, wk, wv, out.self_top_h):
        tensor.retain_grad()
    if siblings:
        ends = [span.stop - 1 for span in slices(layout.actions.lengths)[9:11]]
        loss = out.self_nll[ends].sum()
    else:
        loss = out.world_nll[-1]
    loss.backward()
    # CPU recurrence exposes a differentiable final state at each fork.
    forks = [stop - 1 for stop in layout.segment_offsets[1:] if stop - 1 in layout.parents]
    state = states[forks.index(decision)]
    assert state.dtype == torch.float32 and state.grad.abs().sum() > 0
    for tensor in (k, v, wk, wv, out.self_top_h):
        assert tensor.grad[0].abs().sum() > 0
    if siblings:
        assert wk.grad[w:].count_nonzero() == wv.grad[w:].count_nonzero() == 0
        assert k.grad[1:len(layout.main.self_birth)].count_nonzero() == 0
    assert model.layers[0].gdn.v_proj.weight.grad.abs().sum() > 0
    assert model.layers[0].sw_gate_b.grad.abs().sum() > 0


@pytest.mark.parametrize('disabled', ['gs', 'sw', 'event_bias', 'gdn', 'self_mod'])
def test_single_candidate_and_structural_switches(disabled):
    model = model_for_window(**{'enable_' + disabled: False})
    reference = copy.deepcopy(model)
    row, prescribed = fixed_extreme('B', K=1, M_max=1, S_win_max=3, world_tokens=7, boundaries=3)
    policy = RolloutPolicy('fixed', 1, 1, 3, 0, prescribed=prescribed)
    window, = rollout(model, [row], 'branched', policy).windows
    scores = score_reading_window(reference, window, backend='reference')
    actual = backward_reading_window_packed(model, window, scores, denominator=6, backend='reference')
    expected = backward_reading_window_recompute(reference, window, scores, denominator=6, backend='reference')
    torch.testing.assert_close(actual.total_loss_sum, expected.total_loss_sum)
    for (name, p), other in zip(model.named_parameters(), reference.parameters()):
        assert (p.grad is None) == (other.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, other.grad, atol=2e-6, rtol=3e-4, msg=name)


def test_branch_free_supervision_budget_and_zero_gradients():
    model = make_model(num_hidden_layers=2)
    row = dict(is_doc_end=False, units=[[1, 2, 3], [4, 5, 6, 7]])
    from questra_core.protocol import ProtocolEvent
    events = tuple(ProtocolEvent(EventKind.WORLD_WRITE, tuple(ids)) for ids in row['units'])
    cut = ReadingBoundary(1, 2, False, False, (), None, Coordinates(0, 'fixture', 0, 'cap', 0))
    window = ReadingWindow(row, (cut,), events, 'fixed', ())
    scores = score_reading_window(model, window)
    result = backward_reading_window_packed(model, window, scores, denominator=6)
    assert result.world_target_count == 6
    assert model.vocab_switch.grad is model.b_to_self.grad is model.b_to_world.grad is None
    assert model.layers[0].gs_gate_b.grad is None
    assert model.layers[0].gdn.q_proj.weight.grad.count_nonzero() == 0
    single = ReadingWindow(dict(is_doc_end=False, units=[[1]]), (),
                           (replace(window.main_events[0], token_ids=(1,)),), 'fixed', ())
    seq = compile_reading_window(model, single)
    assert isinstance(seq, CompiledSequence)
    model.zero_grad(set_to_none=True)
    empty = backward_reading_window_packed(model, single, [], denominator=6)
    assert empty.world_target_count == 0 and all(p.grad is None for p in model.parameters())
    demo = model_for_window()
    seq = compile_model_events(mixed_window(True).main_events, demo.config, is_doc_end=True)
    out = demo.forward_packed(seq, backend='reference')
    assert out.logq.numel() == 0
    assert out.self_nll.numel() == seq.target_loss_domain.count(LossDomain.SELF_VSELF)
    assert out.world_nll.numel() == seq.train_world_target_tokens


def test_bf16_cached_packed_replay_against_independent_branches():
    model = model_for_window(compute_dtype='bfloat16')
    reference = copy.deepcopy(model)
    window = mixed_window(True)
    scores = score_reading_window(reference, window, backend='reference')
    with model.step_weight_cache():
        actual = backward_reading_window_packed(model, window, scores, denominator=13,
                                                gradient_checkpointing=True, backend='reference')
    expected = backward_reading_window_recompute(reference, window, scores, denominator=13, backend='reference')
    torch.testing.assert_close(actual.total_loss_sum, expected.total_loss_sum, atol=.005, rtol=0)
    for (name, p), other in zip(model.named_parameters(), reference.parameters()):
        assert (p.grad is None) == (other.grad is None), name
        if p.grad is not None:
            # Shared activations round once after accumulating branch derivatives.
            assert (p.grad - other.grad).norm() <= .05 * other.grad.norm() + 1e-6, name


def test_no_policy_loss_leaves_both_switch_bias_grads_absent():
    model = model_for_window()
    window = mixed_window(True)
    scores = score_reading_window(model, window, backend='reference')
    backward_reading_window_packed(model, window, scores, denominator=13, lambda_act=0., backend='reference')
    assert model.b_to_self.grad is model.b_to_world.grad is None
    assert model.vocab_switch.grad[0].abs().sum() > 0
