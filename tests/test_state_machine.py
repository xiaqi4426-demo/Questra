from types import SimpleNamespace
import pytest
import torch

from questra_core.protocol import (
    compile_autonomous_trajectory, compile_events, EventKind as E, LossDomain, OutputMode,
    ProtocolEvent as Event,
)
from questra_core.state_machine import (
    CutState, ComputedG, init_cut_state, compute_g, commit_token, apply_force_return_world,
    apply_external_load, fork_boundary_decision,
)
from questra_core.init_route_a import clone_with_open_gates
from questra_core.ops.split_vocab_head import start_prob_from_stats, world_vdoc_nll
from questra_training.loss_and_metrics import packed_window_objective
from questra_sampling import BoundaryScores
from questra_sampling.stepwise import replay_steps
from test_model_and_init import make_model, remap_seq


def trajectory(kind):
    insertions = [] if kind == 'none' else [dict(after_unit_id=0,
        self_token_ids=[] if kind == 'immediate' else [5, 6],
        exit_kind='force_return_world' if kind == 'force' else 'switch_to_world')]
    return remap_seq(compile_autonomous_trajectory([[1, 2], [3, 4]], is_doc_end=True,
                                                    insertions=insertions))


def replay(model, seq):
    state = init_cut_state(model, seq.world_token_ids[0], backend="reference")
    computed, h = [], []
    c = model.config
    for t, target in enumerate(seq.target_ids):
        if int(state.mode) != seq.mode[t]:
            assert seq.mode[t] == OutputMode.WORLD
            before = state
            state = apply_force_return_world(state)
            assert (state.clock, state.prev_id, state.last_world_id, state.last_g_clock) == (
                before.clock, before.prev_id, before.last_world_id, before.last_g_clock)
            assert state.gdn_states is before.gdn_states and state.world_kv is before.world_kv
        clock = seq.cut_clock[t]
        if state.clock < clock:
            state = apply_external_load(model, state, seq.token_ids[state.clock:clock], backend="reference")
        world_end = seq.g_world_end[t]
        assert state.clock == clock and state.prev_id == seq.token_ids[clock - 1]
        assert state.g_prev_id == seq.g_prev_id[t] and state.last_world_id == seq.world_token_ids[world_end - 1]
        assert state.world_birth_clocks == seq.world_birth[:world_end]
        assert len(state.world_birth_clocks) - 1 == seq.gw_rope_pos[t]
        current = compute_g(model, state, backend="reference")
        computed.append(current)
        h.append(current.g_hidden)
        if target == c.to_self_token_id:
            kind = 'to_self'
        elif target == c.to_world_token_id:
            kind = 'to_world'
        elif target == c.eos_token_id:
            kind = 'eos'
        else:
            kind = 'world' if current.mode == OutputMode.WORLD else 'self'
        state = commit_token(model, current, target, kind=kind, backend="reference")
    return torch.cat(h), state, computed


@torch.no_grad()
def test_d20_zero_gates_keep_world_predictions_bit_identical(monkeypatch):
    model = make_model()
    prefix = (Event(E.WORLD_WRITE, (10, 11)), Event(E.EXTERNAL_LOAD, (12, 13)))
    enter = Event(E.SWITCH_TO_SELF)
    write = Event(E.SELF_WRITE, (7, 8))
    leave = Event(E.SWITCH_TO_WORLD)
    force = Event(E.FORCE_RETURN_WORLD)
    branches = ((), (enter, write, leave), (enter, leave), (enter, write, force),
                (enter, Event(E.SELF_WRITE, (7, 9)), force))
    world = (14, 15, 16)
    targets = (*world, model.config.eos_token_id)
    def predictions(steps):
        return torch.cat([torch.cat((model.compute_vdoc_logits(g.g_hidden),
            world_vdoc_nll(model.compute_head_stats(g.g_hidden, [y]))[0].reshape(1, 1)), dim=1)
            for g, y in zip(steps, targets, strict=True)])

    expected, counts = None, []
    for branch in branches:
        events = (*prefix, *branch, Event(E.WORLD_WRITE, world))
        seq = remap_seq(compile_events(events, is_doc_end=True), model.config)
        _, terminal, steps = replay(model, seq)
        assert terminal.prev_id == model.config.eos_token_id and terminal.last_world_id == world[-1]
        world_rows = [i for i, dom in enumerate(seq.target_loss_domain) if dom == LossDomain.WORLD_VDOC][-len(targets):]
        signature = [(seq.target_ids[i], seq.g_prev_id[i], seq.world_token_ids[:seq.g_world_end[i]],
                      seq.gw_rope_pos[i]) for i in world_rows]
        incremental = predictions([steps[i] for i in world_rows])
        actual = tuple(replay_steps(model, events, is_doc_end=True))
        slow = predictions([g for g, y in actual[-len(targets):]])
        if expected is None:
            expected = signature, incremental, slow
        assert signature == expected[0]
        assert (incremental - expected[1]).abs().max() == 0.0
        assert (slow - expected[2]).abs().max() == 0.0
        torch.testing.assert_close(slow, incremental)
        self_tokens = [y for g, y in actual if g.mode == OutputMode.SELF]
        counts.append((len(steps), len(self_tokens)))
        if branch and branch[-1] == leave:
            assert self_tokens[-1] == model.config.to_world_token_id
    assert counts[1] == (counts[3][0] + 1, counts[3][1] + 1)
    assert counts[2][1] == 1


def test_external_load_updates_only_world_content_and_real_clock():
    model = make_model()
    cut = init_cut_state(model, 11)
    computed = compute_g(model, cut)
    loaded = apply_external_load(model, cut, 12)
    assert (loaded.clock, loaded.prev_id, loaded.last_world_id) == (2, 12, 12)
    assert loaded.world_birth_clocks == [0, 1] and cut.world_birth_clocks == [0]
    assert loaded.last_g_clock is cut.last_g_clock is None
    assert loaded.gdn_states is cut.gdn_states and loaded.self_kv is cut.self_kv
    with pytest.raises(ValueError, match="plain"):
        apply_external_load(model, cut, [12, model.config.to_world_token_id])
    for token, kind in ((model.config.to_self_token_id, "to_self"), (model.config.eos_token_id, "eos")):
        with pytest.raises(ValueError, match="live WORLD"):
            apply_external_load(model, commit_token(model, computed, token, kind=kind), [12, 13])


@pytest.mark.parametrize('kind', ['none', 'active', 'immediate', 'force'])
def test_sequence_and_incremental_outputs_state_and_full_gradients(kind):
    model = clone_with_open_gates(make_model())
    seq = trajectory(kind)
    full = model.forward_sequence(seq)
    hidden, state, _ = replay(model, seq)
    torch.testing.assert_close(hidden, full.g_hidden, rtol=2e-5, atol=3e-6)
    for a, b in zip(state.gdn_states, full.final_gdn_states):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    for inc, parallel in ((state.world_kv, full.world_kv), (state.self_kv, full.self_kv)):
        for kv, expected in zip(inc, parallel):
            for a, b in zip(kv, expected):
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert state.terminated and state.clock == seq.cut_clock[-1]
    assert state.world_birth_clocks == seq.world_birth
    with pytest.raises(ValueError, match='terminal'):
        compute_g(model, state)
    full_stats = model.compute_head_stats(full.g_hidden, seq.target_ids)
    inc_stats = model.compute_head_stats(hidden, seq.target_ids)
    torch.testing.assert_close(start_prob_from_stats(full_stats), start_prob_from_stats(inc_stats), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(world_vdoc_nll(full_stats)[0], world_vdoc_nll(inc_stats)[0], rtol=1e-6, atol=1e-6)
    # A normalized output's squared norm is nearly constant. Use a genuine
    # target-dependent head loss so tiny cancellation errors do not dominate.
    def diagnostic_nll(stats):
        return (torch.logaddexp(stats[0], torch.logaddexp(stats[3], stats[4])) - stats[2]).sum()
    loss = diagnostic_nll(full_stats) + sum(s.square().sum() for s in full.final_gdn_states)
    iloss = diagnostic_nll(inc_stats) + sum(s.square().sum() for s in state.gdn_states)
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    igrads = torch.autograd.grad(iloss, params, allow_unused=True)
    for p, a, b in zip(params, grads, igrads):
        a = torch.zeros_like(p) if a is None else a
        b = torch.zeros_like(p) if b is None else b
        scale = max(1.0, float(a.abs().max()))
        torch.testing.assert_close(a, b, rtol=4e-4, atol=max(2e-4, 5e-5 * scale))
        assert float(torch.linalg.norm(a - b)) <= 2e-4 * max(1.0, float(torch.linalg.norm(a)))


def test_boundary_one_computed_g_shared_prefix_and_branch_births():
    model = clone_with_open_gates(make_model())
    state = init_cut_state(model, 1)
    result = fork_boundary_decision(model, state, 3)
    assert result.write_self_state.gdn_states is result.no_self_state.gdn_states is result.computed.post_gdn_states
    assert result.write_self_state.world_kv is state.world_kv
    assert result.write_self_state.world_birth_clocks is not result.computed.world_birth_clocks
    stats = model.compute_head_stats(result.computed.g_hidden, [3])
    assert torch.equal(result.p_start, start_prob_from_stats(stats))
    assert torch.equal(result.world_vdoc_nll, world_vdoc_nll(stats)[0])
    assert result.no_self_state.world_birth_clocks == [0, 1]
    scut = commit_token(model, compute_g(model, result.write_self_state), 5, kind='self')
    assert scut.world_kv is state.world_kv
    assert scut.world_birth_clocks is not state.world_birth_clocks
    scut = commit_token(model, compute_g(model, scut), model.config.to_world_token_id, kind='to_world')
    sworld = commit_token(model, compute_g(model, scut), 3, kind='world')
    assert sworld.world_birth_clocks == [0, 4]
    assert state.world_birth_clocks == [0] and result.no_self_state.world_birth_clocks == [0, 1]
    for a, b in zip(result.no_self_state.world_kv, sworld.world_kv):
        for av, bv in zip(a, b):
            torch.testing.assert_close(av, bv, rtol=0, atol=0)
    with pytest.raises(TypeError):
        compute_g(model, result.computed)
    with pytest.raises(TypeError):
        commit_token(model, state, 3, kind='world')
    with pytest.raises(TypeError):
        apply_force_return_world(result.computed)
    with pytest.raises(ValueError, match='m=0'):
        apply_force_return_world(result.write_self_state)


def test_fork_shared_prefix_gradient_accumulation_matches_independent_replays():
    model = clone_with_open_gates(make_model())
    result = fork_boundary_decision(model, init_cut_state(model, 1), 3)
    no_self = compute_g(model, result.no_self_state)
    self_state = commit_token(model, compute_g(model, result.write_self_state), 5, kind='self')
    self_state = apply_force_return_world(self_state)
    self_state = commit_token(model, compute_g(model, self_state), 3, kind='world')
    with_self = compute_g(model, self_state)
    def read_loss(h):
        return world_vdoc_nll(model.compute_head_stats(h, [4]))[0]
    joint = result.world_vdoc_nll + result.p_start.sum() + read_loss(no_self.g_hidden) + read_loss(with_self.g_hidden)
    # Independent full replay includes the common boundary exactly once per
    # branch. Only the last prediction in each branch contributes here.
    seq0 = remap_seq(compile_autonomous_trajectory([[1], [3, 4]], is_doc_end=False, insertions=[]))
    seqs = remap_seq(compile_autonomous_trajectory([[1], [3, 4]], is_doc_end=False,
                  insertions=[dict(after_unit_id=0, self_token_ids=[5], exit_kind='force_return_world')]))
    a, b = model.forward_sequence(seq0), model.forward_sequence(seqs)
    first = model.compute_head_stats(a.g_hidden[:1], [3])
    independent = world_vdoc_nll(first)[0] + start_prob_from_stats(first).sum() + read_loss(a.g_hidden[-1:]) + read_loss(b.g_hidden[-1:])
    torch.testing.assert_close(joint, independent)
    params = [p for p in model.parameters() if p.requires_grad]
    ga = torch.autograd.grad(joint, params, allow_unused=True)
    gb = torch.autograd.grad(independent, params, allow_unused=True)
    for p, x, y in zip(params, ga, gb):
        torch.testing.assert_close(torch.zeros_like(p) if x is None else x,
                                   torch.zeros_like(p) if y is None else y, rtol=5e-4, atol=2e-4)


@pytest.mark.parametrize('deltas', [(1., 2., 3.), (2.,), (-2.,)])
def test_boundary_gradient_weights_follow_sampled_policy_and_rloo(deltas):
    p = torch.tensor([.3], requires_grad=True)
    nll = torch.tensor([12., 8.], requires_grad=True)
    logq = torch.arange(1., 1. + len(deltas)).requires_grad_()
    score = BoundaryScores(12., tuple(12. - 4*d for d in deltas), .7, 4)
    layout = SimpleNamespace(start_g=[0], world=SimpleNamespace(lengths=[0, 1, 1]))
    out = SimpleNamespace(world_nll=nll, p_start=p, logq=logq)
    loss, pred, act = packed_window_objective(layout, out, [score], lambda_act=.5)
    assert pred.item() == pytest.approx(.3 * 12 + .7 * 8)
    dp, dnll, dq = torch.autograd.grad(loss, (p, nll, logq))
    delta = torch.tensor(deltas)
    advantage = ((delta - delta.mean()) * len(delta) / (len(delta)-1)
                 if len(delta) > 1 else delta)
    torch.testing.assert_close(dp, (-2*delta.mean()).reshape(1))
    torch.testing.assert_close(dnll, torch.tensor([.3, .7]))
    torch.testing.assert_close(dq, -2 * .7 * advantage / len(delta))


def test_capped_boundary_excludes_both_policy_terms():
    nll = torch.tensor([2., 3.], requires_grad=True)
    unused = torch.tensor([float('nan')], requires_grad=True)
    layout = SimpleNamespace(start_g=[], world=SimpleNamespace(lengths=[1, 1]))
    out = SimpleNamespace(world_nll=nll, p_start=unused, logq=unused)
    score = BoundaryScores(3., (), 0., 1)
    loss, pred, act = packed_window_objective(layout, out, [score])
    assert loss.item() == pred.item() == 5 and act.item() == 0
    dnll, dpolicy = torch.autograd.grad(loss, (nll, unused), allow_unused=True)
    torch.testing.assert_close(dnll, torch.ones_like(nll))
    assert dpolicy is None


def test_no_grad_inference_and_phase_type_guards():
    model = make_model()
    with torch.no_grad():
        state = init_cut_state(model, 1)
        computed = compute_g(model, state)
        state = commit_token(model, computed, 3, kind='world')
        next_g = compute_g(model, state)
    assert not computed.g_hidden.requires_grad and not next_g.g_hidden.requires_grad
    assert all(not s.requires_grad and s.dtype == torch.float32 for s in state.gdn_states)
    with pytest.raises(ValueError, match='mode'):
        commit_token(model, computed, 5, kind='self')
    with pytest.raises(ValueError, match='ID'):
        commit_token(model, computed, 0, kind='to_self')
