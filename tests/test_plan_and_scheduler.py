import copy
from dataclasses import replace
import hashlib
import json
import os
import subprocess
import sys

import pytest
import torch

from questra_training.plan import WindowMeta, StepPlan, UpdatePlan, build_update_plan, assign_step_windows_lpt
from questra_core.rng import derive_seed, make_generator
from questra_training.scheduler import WSDScheduler


def meta(i, *, doc=None, tokens=100, bucket=0, core=False, split="train", work=None):
    return WindowMeta(str(i), str(i) if doc is None else doc, split, bucket,
                      "core_letter" if core else None, "mixed", False, core,
                      2, tokens, tokens * 3, tokens - 1, tokens + 3,
                      tokens + 7 if work is None else work)


def plan(rows, **kwargs):
    return build_update_plan(rows, **(dict(stage="cold_start", split="train", plan_seed=721,
                             dataset_manifest_sha256="a" * 64, target_batch_world_tokens=1000) | kwargs))


def rehash(data):
    data["plan_sha256"] = hashlib.sha256(json.dumps(
        {k: v for k, v in data.items() if k != "plan_sha256"}, sort_keys=True,
        separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def test_rng_coordinates_are_independent_rank_free_and_stable():
    args = dict(step=4, window_id="甲", boundary_idx=2, candidate_idx=3, token_idx=5, stream_tag="start")
    seed = derive_seed(921, "train", **args)
    assert 0 <= seed < 2 ** 63
    for name in args:
        other = args | {name: (args[name] + 1 if isinstance(args[name], int) else args[name] + "x")}
        assert derive_seed(921, "train", **other) != seed
    assert derive_seed(922, "train", **args) != seed
    assert derive_seed(921, "eval", **args) != seed
    assert derive_seed(1, "ab", window_id="c") != derive_seed(1, "a", window_id="bc")
    a = torch.rand(12, generator=make_generator(921, "train", **args))
    torch.manual_seed(17)
    b = torch.rand(12, generator=make_generator(921, "train", **args))
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    script = "from questra_core.rng import derive_seed; print(derive_seed(9, 'train', window_id='甲'))"
    for hash_seed in ("0", "37"):
        result = subprocess.run([sys.executable, "-c", script], env=os.environ | {"PYTHONHASHSEED": hash_seed},
                                check=True, capture_output=True, text=True)
        assert int(result.stdout) == derive_seed(9, "train", window_id="甲")


def test_plan_covers_split_once_mixes_lengths_documents_and_buckets(tmp_path):
    rows = [meta(i, doc=f"doc-{i // 3}", tokens=(50, 150, 400)[i % 3], bucket=i % 5) for i in range(90)]
    result = plan(rows + [meta("other", split="validation")])
    assert result == plan(list(reversed(rows)))
    assert result.plan_sha256 != plan(rows, plan_seed=722).plan_sha256
    ids = [wid for s in result.steps for wid in s.window_ids]
    assert len(ids) == len(set(ids)) == 90 and set(ids) == {m.window_id for m in rows}
    by_id = {m.window_id: m for m in rows}
    for step in result.steps:
        assert step.unique_documents == len(step.window_ids)
        assert step.world_tokens == sum(by_id[w].n_world_tokens for w in step.window_ids)
        assert step.sup_tokens == sum(by_id[w].n_sup_tokens for w in step.window_ids)
    assert all(len({by_id[w].primary_bucket for w in s.window_ids}) >= 2 for s in result.steps[:-1])
    assert result.total_world_tokens == sum(m.train_world_target_tokens for m in rows)
    assert result.summary_stats["raw_world_tokens"] == sum(m.n_world_tokens for m in rows)
    assert result.summary_stats["world_tokens"]["max"] == max(s.train_world_target_tokens for s in result.steps)
    assert result.summary_stats["unique_documents"]["min"] == min(s.unique_documents for s in result.steps)
    for bucket in range(5):
        assert result.summary_stats["bucket_token_ratios"][str(bucket)] == pytest.approx(
            sum(m.n_world_tokens for m in rows if m.primary_bucket == bucket) / result.summary_stats["raw_world_tokens"])
    path = tmp_path / "update_plan.json"
    result.to_json(path)
    assert UpdatePlan.from_json(path) == UpdatePlan.from_json(result.to_json()) == result
    assert UpdatePlan.from_dict(result.to_dict()) == result


def test_core_letter_exposures_are_separated_and_document_slices_not_batched():
    rows = [meta(i, doc=f"doc-{i // 3}", bucket=i % 5) for i in range(200)]
    rows += [meta("letter-a", doc="letter", bucket=4, core=True), meta("letter-b", doc="letter", bucket=4, core=True)]
    result = plan(rows, min_tail_ratio=0)
    occurrences = [s.step for s in result.steps if any(w.startswith("letter-") for w in s.window_ids)]
    assert len(occurrences) == 2 and occurrences[1] - occurrences[0] >= 10
    assert all(s.unique_documents == len(s.window_ids) for s in result.steps)


def test_same_document_tail_makes_progress_and_small_tail_merges():
    rows = [meta(i, doc="one", core=True, bucket=4) for i in range(1000)]
    result = plan(rows, min_tail_ratio=0)
    assert result.total_windows == result.total_steps == 1000
    assert len({w for s in result.steps for w in s.window_ids}) == 1000
    rows = [meta(i) for i in range(4)]
    result = plan(rows, target_batch_world_tokens=297, min_tail_ratio=.5)
    assert len(result.steps) == 1 and result.steps[0].world_tokens == 400
    assert result.steps[0].cum_world_tokens_after == 396
    assert result.steps[0].unique_documents == 4
    assert plan([], min_tail_ratio=0).total_steps == 0


@pytest.mark.parametrize("field,value", [("n_world_tokens", 0), ("n_units", -1), ("utf8_bytes", -1),
    ("train_world_target_tokens", -1), ("n_sup_tokens", -1), ("estimated_work_tokens", -1), ("primary_bucket", 5)])
def test_rejects_invalid_metadata(field, value):
    with pytest.raises(ValueError):
        plan([replace(meta(1), **{field: value})])


def test_rejects_duplicate_windows_invalid_stage_and_target():
    for rows, kwargs in (([meta(1), meta(1)], {}), ([meta(1)], {"stage": "bad"}),
                         ([meta(1)], {"target_batch_world_tokens": 0}),
                         ([meta(1)], {"min_tail_ratio": -1})):
        with pytest.raises(ValueError):
            plan(rows, **kwargs)


def test_batches_and_cursor_use_scored_targets_and_reject_v1_plans():
    rows = [meta(i, tokens=3) for i in range(5)]
    result = plan(rows, target_batch_world_tokens=5, min_tail_ratio=0)
    assert [s.train_world_target_tokens for s in result.steps] == [6, 4]
    assert [s.cum_world_tokens_after for s in result.steps] == [6, 10]
    assert [s.world_tokens for s in result.steps] == [9, 6]
    legacy = result.to_dict()
    legacy["planner_version"] = "1.0"
    rehash(legacy)
    with pytest.raises(ValueError, match="planner version"):
        UpdatePlan.from_dict(legacy)


def test_hash_and_rehashed_invalid_counts_are_rejected():
    original = plan([meta(i) for i in range(30)]).to_dict()
    damaged = copy.deepcopy(original)
    damaged["steps"][0]["world_tokens"] += 1
    with pytest.raises(ValueError, match="plan_sha256"):
        UpdatePlan.from_dict(damaged)
    for field in ("total_windows", "total_steps", "total_world_tokens", "total_sup_tokens"):
        damaged = copy.deepcopy(original)
        damaged[field] += 1
        rehash(damaged)
        with pytest.raises(ValueError, match="total counts"):
            UpdatePlan.from_dict(damaged)
    for field in ("step", "cum_world_tokens_after"):
        damaged = copy.deepcopy(original)
        damaged["steps"][0][field] += 1
        rehash(damaged)
        with pytest.raises(ValueError, match="contiguous|cumulative"):
            UpdatePlan.from_dict(damaged)


@pytest.mark.parametrize("world_size", [1, 2, 4, 8])
def test_lpt_exact_order_ties_and_empty_ranks(world_size):
    rows = [meta("b", tokens=20, work=100), meta("a", tokens=20, work=100),
            meta("c", tokens=50, work=100), meta("d", tokens=10, work=10), meta("e", tokens=5, work=5)]
    step = StepPlan(0, tuple(m.window_id for m in rows), 105, 100, 120, 5, 105)
    by_id = {m.window_id: m for m in rows}
    ranks = assign_step_windows_lpt(step, by_id, world_size)
    expected, loads = [[] for _ in range(world_size)], [0] * world_size
    for wid in ("c", "a", "b", "d", "e"):
        rank = min(range(world_size), key=lambda r: (loads[r], r))
        expected[rank].append(wid)
        loads[rank] += by_id[wid].estimated_work_tokens
    assert ranks == expected
    if world_size == 8:
        assert ranks[5:] == [[], [], []]
    with pytest.raises(ValueError):
        assign_step_windows_lpt(step, by_id, 0)


@pytest.mark.parametrize("stage,total,warmup,decay,minimum", [
    ("cold_start", 4_000_000, 260_000, 3_600_000, .2),
    ("autonomous", 196_000_000, 6_550_000, 156_800_000, .1)])
def test_wsd_defaults_first_step_and_boundary_continuity(stage, total, warmup, decay, minimum):
    s = WSDScheduler(stage, total)
    assert (s.warmup_tokens, s.decay_start_tokens, s.min_lr_ratio) == (warmup, decay, minimum)
    assert s.multiplier_at(0) == s.multiplier_at(-100) == 0
    assert s.multiplier_at(warmup) == s.multiplier_at(decay) == 1
    assert s.multiplier_at(warmup - 1) == pytest.approx(1, abs=1 / warmup + 1e-15)
    assert s.multiplier_at(decay + 1) == pytest.approx(1, abs=1e-5)
    assert s.multiplier_at(total) == s.multiplier_at(total + 10) == minimum
    assert s.multiplier_at((decay + total) // 2) == pytest.approx((1 + minimum) / 2)
    if stage == "cold_start":
        assert s.multiplier_at(16384) == pytest.approx(0.06301538461538461)
    s.commit_tokens(total + 10)
    assert s.cum_world_tokens == total + 10


def test_explicit_integer_thresholds_degenerate_segments_and_large_clocks():
    s = WSDScheduler("cold_start", 100, warmup_tokens=0, decay_start_tokens=100)
    assert s.multiplier_at(0) == s.multiplier_at(99) == 1
    assert s.multiplier_at(100) == s.multiplier_at(101) == .2
    t = 2 ** 60
    s = WSDScheduler("autonomous", t, warmup_tokens=0, decay_start_tokens=t - 2)
    assert s.multiplier_at(t - 2) == 1
    assert s.multiplier_at(t - 1) == pytest.approx(.55)
    assert s.multiplier_at(t) == .1
    s.commit_tokens(t)
    assert s.commit_tokens(1) == t + 1
    s = WSDScheduler("cold_start", 100, warmup_tokens=100, decay_start_tokens=100)
    assert s.multiplier_at(99) == .99 and s.multiplier_at(100) == .2


def test_apply_lr_before_commit_and_restore_without_compounding_or_skipping():
    params = [torch.nn.Parameter(torch.tensor(1.)), torch.nn.Parameter(torch.tensor(2.))]
    optimizer = torch.optim.SGD([dict(name="a", params=[params[0]], lr=.01),
                                 dict(name="b", params=[params[1]], lr=.02)])
    s = WSDScheduler("cold_start", 4_000_000)
    lrs = s.apply_step_lr(optimizer, cum_after_step=16384)
    assert lrs == pytest.approx(dict(a=.01 * 16384 / 260000, b=.02 * 16384 / 260000))
    assert s.cum_world_tokens == s.committed_steps == 0
    assert s.apply_step_lr(optimizer, cum_after_step=16384) == lrs
    params[0].grad = torch.ones_like(params[0])
    optimizer.step()
    assert params[0].item() == pytest.approx(1 - lrs["a"])
    assert s.commit_tokens(16384) == 16384
    restored = WSDScheduler("cold_start", 4_000_000)
    restored.load_state_dict(json.loads(json.dumps(s.state_dict())))
    assert restored.state_dict() == s.state_dict()
    next_lrs = restored.apply_step_lr(optimizer, {"a": .01, "b": .03}, 32768)
    assert next_lrs == pytest.approx(dict(a=.01 * 32768 / 260000, b=.03 * 32768 / 260000))
    assert restored.cum_world_tokens == 16384 and restored.committed_steps == 1
    restored.commit_tokens(16384)
    assert restored.cum_world_tokens == 32768 and restored.committed_steps == 2
    for key, value in (("stage", "autonomous"), ("total_world_tokens", 3), ("warmup_tokens", 2),
                       ("decay_start_tokens", 3), ("min_lr_ratio", .7), ("cum_world_tokens", 3.5),
                       ("committed_steps", -1)):
        with pytest.raises(ValueError):
            restored.load_state_dict(s.state_dict() | {key: value})


@pytest.mark.parametrize("kwargs", [dict(stage="bad"), dict(total_world_tokens=0), dict(warmup_tokens=2.0),
    dict(warmup_tokens=90, decay_start_tokens=50), dict(decay_start_tokens=101),
    dict(min_lr_ratio=float("nan")), dict(warmup_ratio=-.1), dict(decay_ratio=1.1)])
def test_scheduler_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        WSDScheduler(**(dict(stage="cold_start", total_world_tokens=100) | kwargs))


def test_multiwindow_core_exposures_preserve_order_and_halfway_start():
    rows = [meta(i, doc=f'doc-{i // 3}', bucket=i % 5) for i in range(200)]
    groups = [['exp0-z', 'exp0-a'], ['exp1-z', 'exp1-a']]
    for group in groups:
        rows.extend(replace(meta(wid, doc='letter', bucket=4, core=True), window_index=i)
                    for i, wid in enumerate(group))
    result = plan(rows, core_letter_exposures=[g[::-1] for g in groups], min_tail_ratio=0)
    locations = {wid: step.step for step in result.steps for wid in step.window_ids}
    order = [wid for step in result.steps for wid in step.window_ids if wid.startswith('exp')]
    assert order == sum(groups, [])
    assert locations['exp0-a'] == locations['exp0-z'] + 1
    assert locations['exp1-a'] == locations['exp1-z'] + 1
    assert abs(locations['exp1-z'] - locations['exp0-z'] - result.total_steps / 2) <= 1
    assert all(s.unique_documents == len(s.window_ids) for s in result.steps)
    assert result == plan(rows[::-1], core_letter_exposures=groups, min_tail_ratio=0)
