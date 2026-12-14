"""The public rollout returns portable trajectories, with no slot or graph lifetime."""
from collections import Counter
from dataclasses import fields, is_dataclass, replace
import weakref

import pytest
import torch

from questra_core.init_route_a import clone_with_open_gates
from questra_core.protocol import compile_model_events
from questra_evaluation.oracle import score_reading_window
from questra_sampling import Candidate, PrescribedAction, RolloutPolicy, rollout
from questra_sampling import sampler
from questra_sampling.engine import Engine
from questra_sampling.stepwise import replay_steps
from questra_training.autonomous import compile_reading_window
from test_model_and_init import make_model
from test_c05_autonomous import cpu_threads


def sample_row(wid="a"):
    return dict(document_id=wid, window_id=wid, units=[[1, 2], [3], [5, 4, 6], [7, 8]],
                is_doc_end=True)


def test_sampling_waves_group_local_lengths_and_restore_replay_order(monkeypatch):
    rows = [dict(sample_row(str(n)), units=[[1], [2] * (n - 1)]) for n in (8, 2, 7, 3)]
    policy = RolloutPolicy("v", 2, 2, 4, 92, max_groups=2)
    model = opened_model()
    waves = []
    run = sampler._Queue.run

    def observe(queue):
        windows = run(queue)
        waves.append([w.row["window_id"] for w in windows])
        return windows

    monkeypatch.setattr(sampler._Queue, "run", observe)
    grouped = rollout(model, rows, "branched", policy).windows
    assert waves == [["2", "3"], ["7", "8"]]
    assert [w.row for w in grouped] == rows
    for row, w in zip(rows, grouped):
        single, = rollout(model, [row], "branched", policy).windows
        assert w.main_events == single.main_events
        assert w.boundaries == single.boundaries


def opened_model(**kwargs):
    model = clone_with_open_gates(make_model(num_hidden_layers=2, **kwargs))
    rng = torch.Generator().manual_seed(18)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "kappa" in name or "event_bias" in name:
                p.normal_(generator=rng)
    return model


def scripted():
    tails = (Candidate((9, 10, 11), "force_return_world"), Candidate((), "natural_to_world"),
             Candidate((12,), "natural_to_world"))
    return {(wid, i): PrescribedAction((i + int(wid == "b")) % 2 == 0, tails)
            for wid in ("a", "b") for i in range(3)}


def portable(obj):
    if is_dataclass(obj):
        return all(portable(getattr(obj, field.name)) for field in fields(obj))
    if isinstance(obj, dict):
        return all(map(portable, obj.values()))
    if isinstance(obj, (list, tuple)):
        return all(map(portable, obj))
    return isinstance(obj, (int, float, str, bytes, type(None)))


@pytest.mark.parametrize("prescribed", [None, scripted()])
def test_refill_and_window_order_are_not_random_coordinates(prescribed, monkeypatch):
    model = opened_model()
    with torch.no_grad():
        model.b_to_self.fill_(2.7)
        model.b_to_world.fill_(1.)
    policy = RolloutPolicy("v", 3, 3, 6, 92, step=4, prescribed=prescribed)
    rows = [sample_row(), sample_row("b")]
    original = sampler._Queue._tick
    ticks = []

    def observe(queue):
        ticks.append([(j.group.boundary.rng.window_occurrence, j.group.boundary.rng.cut, j.index)
                      for j in queue.active])
        return original(queue)

    monkeypatch.setattr(sampler._Queue, "_tick", observe)
    first = rollout(model, rows, "branched", replace(policy, max_active=2, max_groups=3))
    assert portable(first)
    if prescribed:
        # Window b advances while a is blocked, then takes the next free slot.
        assert ticks[0][0] == ("a", 0, 0)
        assert ("b", 1, 0) in ticks[1]
        counts = Counter(job for tick in ticks for job in tick)
        assert counts["a", 0, 0] == 3 and counts["a", 0, 1] == 1
    second = rollout(model, reversed(rows), "branched", replace(policy, max_active=1, max_groups=1))
    for w, v in zip(first.windows, reversed(second.windows), strict=True):
        assert w.main_events == v.main_events
        assert w.boundaries == v.boundaries
        expected = score_reading_window(model, w, backend="reference")
        for i, (b, score, alt, ref) in enumerate(zip(w.boundaries, w.scores, v.scores, expected, strict=True)):
            assert b.rng.cut == i and b.rng.step == 4 and b.rng.window_occurrence == w.row["window_id"]
            if b.entered_self:
                assert b.main is b.candidates[0] and b.selected_idx == 0
            assert score.target_count == ref.target_count
            for field in ("baseline_nll", "candidate_nll", "sampled_logq", "main_eos_nll"):
                assert getattr(score, field) == pytest.approx(getattr(ref, field), abs=2e-5)
                assert getattr(score, field) == pytest.approx(getattr(alt, field), abs=2e-6)
            if b.can_add_self:
                assert score.p_start == pytest.approx(ref.p_start, abs=2e-6)
        layout = compile_reading_window(model, w)
        packed = model.forward_packed(layout, backend="reference")
        wanted = [q for s in w.scores for q in s.sampled_logq]
        torch.testing.assert_close(packed.logq, torch.tensor(wanted), atol=3e-6, rtol=1e-5)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_equal_layout_zero_gates_is_bit_identical_per_target(dtype, monkeypatch):
    model = make_model(num_hidden_layers=2, compute_dtype=dtype, head_chunk_size=7)
    policy = RolloutPolicy("v", 3, 3, 6, 42, prescribed=scripted())
    seen = []
    score_groups = Engine.score_groups

    def observe(engine, pool, groups, **kwargs):
        result = score_groups(engine, pool, groups, **kwargs)
        for matrix in result:
            if matrix.shape[0] > 1:
                assert matrix.shape[0] == 4
                assert torch.equal(matrix, matrix[:1].expand_as(matrix))
                seen.append(matrix.shape[1])
        return result

    monkeypatch.setattr(Engine, "score_groups", observe)
    result = rollout(model, [sample_row(), sample_row("b")], "branched", policy)
    assert sorted(seen) == [1, 1, 3, 3, 3, 3]
    for w in result.windows:
        assert all(s.delta == (0., 0., 0.) for s in w.scores)
        assert w.scores[-1].main_eos_nll > 0


def test_complement_uniform_and_scores_independent_of_selected_index():
    model = opened_model()
    row = sample_row("b")
    row["units"] = row["units"][:2]
    decisions = {}
    for seed in range(30):
        policy = RolloutPolicy("v", 3, 3, 6, seed, prescribed=scripted())
        w, = rollout(model, [row], "branched", policy).windows
        b, = w.boundaries
        draw = torch.randint(3, (), generator=torch.Generator().manual_seed(b.rng.seed("complement_choice")))
        assert b.selected_idx == int(draw)
        decisions[b.selected_idx] = w.scores[0]
        if len(decisions) == 3:
            break
    assert set(decisions) == {0, 1, 2}
    assert decisions[0] == decisions[1] == decisions[2]
    assert len(set(decisions[0].delta)) > 1


@pytest.mark.parametrize("enter,content,natural", [
    (False, (), False), (True, (), True), (True, (9,), True), (True, (9, 10), False)])
def test_main_only_replays_each_g_and_state_and_never_fills_siblings(enter, content, natural):
    model = opened_model()
    row = sample_row()
    exit_kind = "natural_to_world" if natural else "force_return_world"
    script = PrescribedAction(enter, (Candidate(content, exit_kind),) if enter else ())
    policy = RolloutPolicy("v", 8, 2, 2, 42, prescribed={("a", i): script for i in range(3)},
                           calibration=True)
    w, = rollout(model, [row], "main_only", policy).windows
    assert not w.scores and all(not b.candidates and b.selected_idx is None for b in w.boundaries)
    assert [b.can_add_self for b in w.boundaries] == [True, not content, not content]
    seq = compile_model_events(w.main_events, model.config, is_doc_end=True)
    trace = list(replay_steps(model, w.main_events, is_doc_end=True))
    full = model.forward_sequence(seq, backend="reference")
    assert [g.cut_clock for g, _ in trace] == seq.cut_clock
    for i, (g, target) in enumerate(trace, 1):
        assert seq.target_ids[i-1] == target
        torch.testing.assert_close(g.g_hidden[0], full.g_hidden[i-1], rtol=1e-5, atol=3e-6)
        _, states, _ = model.g_forward(seq.g_prev_id[:i], seq.mode[:i], seq.cut_clock[:i],
            seq.gdn_delta_tau[:i], full.world_kv, full.self_kv, seq.world_birth, seq.self_birth,
            seq.g_world_end[:i], seq.g_self_end[:i], full.self_top_h, backend="reference")
        for actual, expected in zip(g.post_gdn_states, states, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
    predicted = model.forward_packed(seq, backend="reference").world_nll
    assert w.initial_nll + sum(b.main_nll for b in w.boundaries) == pytest.approx(predicted.sum().item(), abs=1e-5)
    assert w.main_eos_nll == pytest.approx(predicted[-1].item(), abs=1e-6)


def test_kv_pool_and_cache_release_and_refresh(monkeypatch):
    model = opened_model(compute_dtype="bfloat16")
    policy = RolloutPolicy("v", 3, 3, 3, 42, prescribed=scripted(), max_groups=1)
    pools = []
    encode = Engine.preencode_world

    def observe(engine, pool, row, tokens):
        pools.append(weakref.ref(pool))
        assert engine.model is model
        assert pool.keys.dtype == pool.values.dtype == torch.bfloat16
        assert pool.states.dtype == torch.float32
        pool.births.fill_(-99)
        encode(engine, pool, row, tokens)
        assert row.world_len == 0 and pool.births[:len(tokens)].tolist() == [-99] * len(tokens)

    monkeypatch.setattr(Engine, "preencode_world", observe)
    with model.step_weight_cache():
        first, = rollout(model, [sample_row()], "branched", policy).windows
        assert all(ref() is None for ref in pools)
        assert model._weight_cache.entries and model.vocab_legacy.dtype == torch.float32
        assert first.boundaries[0].can_add_self
        for b, s in zip(first.boundaries[1:], first.scores[1:]):
            assert not b.can_add_self and b.s_used == 3 and not b.candidates and not s.delta
        assert first.scores[-1].main_eos_nll > 0
    assert model._weight_cache is None
    with torch.no_grad():
        model.vocab_switch[0].add_(1.)
    second, = rollout(model, [sample_row()], "branched", replace(policy, weight_version="v2")).windows
    assert second.scores[0].p_start != first.scores[0].p_start
    assert model._weight_cache is None and all(ref() is None for ref in pools)


@pytest.mark.parametrize("wid", ["a", "b"])
def test_external_load_reveals_world_without_committing_a_probe(wid):
    model = opened_model()
    row = dict(sample_row(wid), external_loads={0: (3, 4), 1: (8, 9, 10), 2: (3,)})
    policy = RolloutPolicy("v", 3, 3, 3, 42, prescribed=scripted())
    w, = rollout(model, [row], "branched", policy).windows
    for actual, ref in zip(w.scores, score_reading_window(model, w), strict=True):
        assert actual.baseline_nll == pytest.approx(ref.baseline_nll, abs=2e-5)
        assert actual.candidate_nll == pytest.approx(ref.candidate_nll, abs=2e-5)
        assert actual.sampled_logq == pytest.approx(ref.sampled_logq, abs=3e-6)
    assert sum(s.target_count for s in w.scores) == 7
    seq = compile_model_events(w.main_events, model.config, is_doc_end=True)
    assert max(seq.gdn_delta_tau) == 4
    assert w.initial_nll + sum(b.main_nll for b in w.boundaries) == pytest.approx(
        model.forward_packed(seq).world_nll.detach().sum().item(), abs=1e-5)


@torch.no_grad()
def test_slice_disables_only_future_reads_and_preserves_post_exit_gdn():
    from questra_core.state_machine import compute_g, commit_token, init_cut_state

    model = opened_model()
    row = dict(sample_row(), units=[[1], [3, 4]])
    action = PrescribedAction(True, (Candidate((8,), "natural_to_world"),))
    policy = RolloutPolicy("v", 4, 2, 2, 42, prescribed={("a", 0): action},
                           slices=frozenset({("a", 0)}))
    w, = rollout(model, [row], "main_only", policy).windows
    boundary, = w.boundaries
    c = model.config
    state = init_cut_state(model, 1)
    for token, kind in [(c.to_self_token_id, "to_self"), (8, "self"), (c.to_world_token_id, "to_world")]:
        state = commit_token(model, compute_g(model, state), token, kind=kind)
    assert all(x.count_nonzero() > 0 for x in state.gdn_states)
    for enabled, observed in [(True, boundary.main_nll), (False, boundary.disabled_nll)]:
        c.enable_gs = c.enable_self_mod = enabled
        current, total = state, 0.
        for target in (3, 4, c.eos_token_id):
            computed = compute_g(model, current)
            doc, _, chosen, _, _ = model.compute_head_stats(computed.g_hidden, [target])
            total += (doc - chosen).item()
            current = commit_token(model, computed, target, kind="eos" if target == c.eos_token_id else "world")
        assert observed == pytest.approx(total, abs=2e-6)
    assert boundary.main_nll != boundary.disabled_nll
