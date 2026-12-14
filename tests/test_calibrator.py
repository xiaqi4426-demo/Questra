"""W3: fixed-pool mathematics, causal rollout replay, and immutable #3 export."""
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from questra_core.bundle import load_model_bundle, save_model_bundle
from questra_core.init_route_a import clone_with_open_gates
from questra_core.protocol import compile_autonomous_trajectory
from questra_data.plain_tokenizer import sha256_bytes
from questra_data.validator import validate_dataset
from questra_training import calibrator as cal
from questra_training.param_groups import bundle_param_group_map, audit_param_groups, build_optimizer_param_groups
from test_model_and_init import make_model

ROOT = Path(__file__).resolve().parents[1]
PLAIN = ROOT / "data_local/artifacts/tokenizers/60017021b1b2309396fc223613422d4a03f9c92ee479535e2e20c71fdd453e3a/tokenizer_plain.json"


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def row(units, *, wid="window", doc_end=True):
    return dict(window_id=wid, units=[dict(token_ids=t) for t in units], n_units=len(units),
                n_world_tokens=sum(map(len, units)), is_doc_end=doc_end, split="train_autonomous")


def save_source(tmp_path, model, tokenizer=PLAIN):
    source = tmp_path / "bundle_2_5"
    model.b_to_self.requires_grad_(False)
    save_model_bundle(source, model,
        param_group_map=bundle_param_group_map(model), base_metadata={"repo_id": "W3-test"},
        init_metadata={"starting_point": "#2.5"}, tokenizer_plain_path=tokenizer)
    return source


def test_constant_offsets_analytic_solution_and_statistics():
    result = cal.solve_logit_bias_bisection([2.5] * 7)
    expected = math.log(.2 / .8) - 2.5
    assert result["solved_bias_fp64"] == pytest.approx(expected, abs=1e-15)
    assert result["bracket_lo_fp64"] == result["bracket_hi_fp64"] == expected
    assert result["boundary_count"] == 7
    assert result["residual_fp64"] < 1e-15
    assert result["residual_fp32"] < 1e-7
    assert result["mean_slope_p_1_minus_p"] == pytest.approx(.16, abs=1e-7)
    for key in ("p10", "p50", "p90"):
        assert result[key] == pytest.approx(.2, abs=1e-7)


@pytest.mark.parametrize("offsets,p0", [([-10000., 10000.], .2), ([-10000.] * 4, .99),
                                       ([10000.] * 4, .01), ([-1000., 1000.], .5)])
def test_extreme_finite_offsets(offsets, p0):
    result = cal.solve_logit_bias_bisection(offsets, p0)
    assert result["residual_fp64"] <= 1e-7
    assert all(math.isfinite(v) for v in result.values())
    assert result["bracket_lo_fp64"] <= result["solved_bias_fp64"] <= result["bracket_hi_fp64"]


def test_fp32_adjacent_ulp_selection_minimizes_actual_residual():
    # Cancellation makes nearest-to-FP64 bias different from best FP32 execution.
    improved = False
    for offset in (.125, 1.234567, 123.4567, -10000.123, -.1234567, 10.12345):
        x = torch.tensor([offset], dtype=torch.float64)
        result = cal.solve_logit_bias_bisection(x)
        rounded = torch.tensor(result["solved_bias_fp64"], dtype=torch.float32)
        candidates = [rounded, torch.nextafter(rounded, torch.tensor(-math.inf)),
                      torch.nextafter(rounded, torch.tensor(math.inf))]
        errors = [abs(torch.sigmoid(x.float() + b).double().mean().item() - .2) for b in candidates]
        assert result["stored_bias_fp32"] in [b.item() for b in candidates]
        assert result["residual_fp32"] == min(errors)
        improved |= min(errors) < errors[0]
    assert improved


@pytest.mark.parametrize("p0", [0, 1, -1, 2, math.inf, -math.inf, math.nan])
def test_invalid_target_rejected(p0):
    with pytest.raises(ValueError, match="target_p0"):
        cal.solve_logit_bias_bisection([0.], p0)


@pytest.mark.parametrize("offsets", [[], [[1., 2.]], 0., [math.nan], [math.inf], [-math.inf]])
def test_invalid_offsets_rejected(offsets):
    with pytest.raises(ValueError, match="offsets"):
        cal.solve_logit_bias_bisection(offsets)


def test_solver_termination_and_unrepresentable_bias():
    with pytest.raises(ValueError, match="converge"):
        cal.solve_logit_bias_bisection([0., 8.], max_iter=1)
    with pytest.raises(ValueError, match="FP32|FP64 precision"):
        cal.solve_logit_bias_bisection([1e100])
    with pytest.raises(ValueError):
        cal.solve_logit_bias_bisection([0.], tol=math.nan)


def test_budget_checks_and_single_unit_skip():
    from questra_sampling import RolloutPolicy
    model = make_model(num_hidden_layers=2)
    offsets, totals, a, z = cal._rollout_pool(model, [row([[1, 2]])],
        m_max=2, s_win_max=2, seed=5, phase="calibration_pass2")
    assert totals["skipped_single_unit_windows"] == 1 and offsets == a == z == []
    for m_max, s_win_max in [(0, 1), (2, 1), (1.0, 2), (True, 2)]:
        with pytest.raises(ValueError, match="budgets"):
            RolloutPolicy("v", 1, m_max, s_win_max, 5)


def test_two_boundary_analytic_model_and_honest_report(tmp_path, monkeypatch):
    source = save_source(tmp_path, make_model(num_hidden_layers=2))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "dataset_manifest.json").write_text("{}")
    n_windows = 5000
    rows = [row([[1], [2], [3]], wid=str(i), doc_end=False) for i in range(n_windows)]
    monkeypatch.setattr(cal, "_read_windows", lambda path: rows)
    original_loader = cal.load_model_bundle

    def load_analytic(path):
        model, manifest = original_loader(path)
        model.forward_sequence = lambda sequence, **kwargs: SimpleNamespace(
            g_hidden=torch.zeros(2, 16, device=model.b_to_self.device))
        model.start_stats = lambda h: (torch.zeros(len(h)), torch.zeros(len(h)))
        return model, manifest

    monkeypatch.setattr(cal, "load_model_bundle", load_analytic)

    def analytic(model, rows, mode, policy):
        assert mode == "main_only"
        b = model.b_to_self.item()
        q = torch.sigmoid(torch.tensor(b, dtype=torch.float64)).item()
        windows = []
        for window in rows:
            # Uniform stratified draws give an exact fixed pool for this policy.
            first = (int(window["window_id"]) + .5) / n_windows < q
            x2 = 8.0 if first else 0.0
            q2 = torch.sigmoid(torch.tensor(b + x2, dtype=torch.float64)).item()
            second = ((int(window["window_id"]) * 79 + 137) % n_windows + .5) / n_windows < q2
            cuts = [SimpleNamespace(start_projection=a, logz_doc=0., p_start=p, can_add_self=True,
                    entered_self=enter, main=SimpleNamespace(content=()))
                    for a, p, enter in ((0., q, first), (x2, q2, second))]
            windows.append(SimpleNamespace(boundaries=cuts))
        return SimpleNamespace(windows=windows)

    monkeypatch.setattr(cal, "rollout", analytic)
    report = cal.calibrate_b_to_self(source, dataset, tmp_path / "bundle_3", m_max=1, s_win_max=2,
                                     validate_dataset_strict=False,
                                     eval_re_rollout_window_limit=n_windows)
    assert report["pool_policy_bias_b1"] == pytest.approx(math.log(.2 / .8), abs=1e-7)
    assert report["solved_bias_fp64"] == pytest.approx(-2.076443, abs=1e-6)
    assert report["fixed_pool_mean_at_b2_fp64"] == pytest.approx(.2, abs=1e-12)
    b2 = report["solved_bias_fp64"]
    q, q8 = [torch.sigmoid(torch.tensor(b2 + x, dtype=torch.float64)).item() for x in (0., 8.)]
    expectation = (q + (1 - q) * q + q * q8) / 2
    assert expectation == pytest.approx(.160757, abs=1e-6)
    assert report["diagnostic_on_policy_mean_at_b2"] == pytest.approx(expectation, abs=1e-4)
    assert abs(report["diagnostic_on_policy_mean_at_b2"] - .2) > .03
    assert report["c09_full_eval_complete"] is False


@pytest.fixture
def compliant_dataset(tmp_path):
    # Reuse the stable data-validator fixture, independent of concurrent W4 edits.
    spec = importlib.util.spec_from_file_location("w3_dataset_fixture", ROOT / "tests/test_validator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dataset = module.MiniDataset(tmp_path / "dataset_v1", PLAIN)
    for i, window in enumerate(dataset.rows[module.AUTO]):
        if window["is_core_letter"]:
            continue  # preserve two-exposure identity ledger
        texts = [f"A{i}.\n", f"B{i}.\n"] + ([f"C{i}.\n"] if i % 2 else [])
        units = [dataset.unit(text, j) for j, text in enumerate(texts)]
        data = "".join(texts).encode()
        window.update(units=units, n_units=len(units), n_world_tokens=sum(u["n_tokens"] for u in units),
                      utf8_bytes=len(data), doc_canonical_utf8_bytes=len(data),
                      doc_canonical_sha256=sha256_bytes(data))
    windows = dataset.rows[module.AUTO]
    total = sum(w["n_world_tokens"] for w in windows)
    dataset.calibration.update(target_world_tokens=total, actual_world_tokens=total,
                               window_ids=[w["window_id"] for w in reversed(windows)],
                               bucket_token_ratios={str(b): sum(w["n_world_tokens"] for w in windows
                                   if w["primary_bucket"] == b) / total for b in range(5)})
    dataset.write()
    validation = validate_dataset(dataset.directory, c01_lock_path=cal.DEFAULT_LOCK)
    assert validation.ok, validation.issues
    return dataset


@torch.no_grad()
def test_strict_real_vocab_end_to_end_and_immutability(tmp_path, compliant_dataset, monkeypatch):
    model = clone_with_open_gates(make_model(num_hidden_layers=2, hidden_size=16,
                                            plain_vocab_size=151643, v_doc_size=151669,
                                            vocab_size=151936, compute_dtype="bfloat16", head_chunk_size=4096))
    model.b_to_world.fill_(-.75)
    source = save_source(tmp_path, model)
    before = cal._files_sha256(source)
    dataset_before = cal._files_sha256(compliant_dataset.directory)
    ordered = cal._read_windows(compliant_dataset.directory)
    expected_pool = []
    for window in ordered:
        if window["n_units"] == 1:
            continue
        sequence = compile_autonomous_trajectory(window["units"], is_doc_end=window["is_doc_end"], insertions=[])
        full = model.forward_sequence(sequence)
        ends, total = [], 0
        for unit in window["units"][:-1]:
            total += len(unit["token_ids"])
            ends.append(total - 1)
        h = full.g_hidden[ends].float()
        stats = model.compute_head_stats(h, [-100] * len(ends), compute_dtype=torch.float32)
        expected_pool.extend(((h @ model.vocab_switch[0]).double() - stats[0].double()).tolist())
    original_solve = cal.solve_logit_bias_bisection
    pools = []

    def capture(offsets, *args, **kwargs):
        pools.append(list(offsets))
        return original_solve(offsets, *args, **kwargs)

    monkeypatch.setattr(cal, "solve_logit_bias_bisection", capture)
    report_path = tmp_path / "calibration_report.json"
    output = tmp_path / "bundle_3"
    report = cal.calibrate_b_to_self(source, compliant_dataset.directory, output,
                                     m_max=2, s_win_max=4, report_path=report_path, device="cpu",
                                     eval_re_rollout_window_limit=4)
    assert pools[0] == expected_pool  # exact Core rounding; no alternative projection
    assert report["M1"] == len(expected_pool) == sum(w["n_units"] - 1 for w in ordered)
    assert report["M2"] > 0
    for stage in ("pass1", "pass2"):
        assert report[stage]["fixed_pool_mean_fp32"] == pytest.approx(.20, abs=1e-7)
    assert report["skipped_single_unit_windows"] == 2
    assert report["calibration_window_ids"] == compliant_dataset.calibration["window_ids"]
    assert report["validate_dataset_strict"] is True
    assert report["c09_full_eval_complete"] is False
    assert cal._files_sha256(source) == before
    assert cal._files_sha256(compliant_dataset.directory) == dataset_before
    restored, _ = load_model_bundle(output)
    for name, parameter in model.named_parameters():
        if name != "b_to_self":
            assert torch.equal(cal._parameter_bytes(parameter), cal._parameter_bytes(dict(restored.named_parameters())[name]))
    assert restored.b_to_self.item() == report["stored_bias_fp32"]
    assert restored.b_to_self.requires_grad and not restored.vocab_reserved.requires_grad
    audit = audit_param_groups(restored, build_optimizer_param_groups(restored, "autonomous"), "autonomous")
    assert audit["active_group_count"] == report["autonomous_active_group_count"] == 19
    metadata = json.loads((output / "init_metadata.json").read_text())
    assert metadata["starting_point"] == "#3"
    assert metadata["autonomous_step"] == metadata["cum_world_tokens"] == 0
    assert metadata["source_manifest_sha256"] == before["manifest.json"]
    assert json.loads(report_path.read_text()) == report
    with pytest.raises(FileExistsError):
        cal.calibrate_b_to_self(source, compliant_dataset.directory, output, m_max=2, s_win_max=4)


def test_invalid_dataset_stops_before_model_forward(tmp_path):
    with pytest.raises(ValueError, match="dataset validation failed"):
        cal.calibrate_b_to_self(tmp_path / "missing_source", tmp_path / "bad_data",
                                tmp_path / "out", m_max=1, s_win_max=1)


def test_empty_first_and_second_pools_fail(tmp_path, monkeypatch):
    source = save_source(tmp_path, make_model(num_hidden_layers=2))
    dataset = tmp_path / "data"
    monkeypatch.setattr(cal, "_read_windows", lambda path: [row([[1]])])
    with pytest.raises(ValueError, match="M1"):
        cal.calibrate_b_to_self(source, dataset, tmp_path / "out", m_max=1, s_win_max=1,
                                validate_dataset_strict=False)
    monkeypatch.setattr(cal, "_read_windows", lambda path: [row([[1], [2]], doc_end=False)])

    monkeypatch.setattr(cal, "_rollout_pool", lambda *args, **kwargs: ([], {}, [], []))
    with pytest.raises(ValueError, match="M2"):
        cal.calibrate_b_to_self(source, dataset, tmp_path / "out", m_max=1, s_win_max=1,
                                validate_dataset_strict=False)


@pytest.mark.parametrize("name", ["b_to_world", "vocab_switch", "vocab_reserved"])
def test_backend_parameter_mutation_prevents_publication(tmp_path, monkeypatch, name):
    source = save_source(tmp_path, make_model(num_hidden_layers=2))
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "dataset_manifest.json").write_text("{}")
    monkeypatch.setattr(cal, "_read_windows", lambda path: [row([[1], [2]], doc_end=False)])

    original = cal.rollout

    def mutate(model, *args, **kwargs):
        result = original(model, *args, **kwargs)
        getattr(model, name).reshape(-1)[0].add_(1)
        return result

    monkeypatch.setattr(cal, "rollout", mutate)
    with pytest.raises(RuntimeError, match="protected parameter"):
        cal.calibrate_b_to_self(source, dataset, tmp_path / "out", m_max=1, s_win_max=1,
                                validate_dataset_strict=False)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize('target', [.2, .33338, .5])
@torch.no_grad()
def test_large_paired_logits_match_real_core_and_best_fp32_probability(target):
    from questra_core.ops.split_vocab_head import start_prob_from_stats
    model = make_model(num_hidden_layers=1, compute_dtype='float32')
    model.vocab_legacy.zero_()
    model.vocab_legacy[0, 0] = 10000
    model.vocab_switch.zero_()
    model.vocab_switch[0, 0] = 10000
    hidden = torch.zeros(3, model.config.hidden_size)
    hidden[:, 0] = 1
    model.b_to_self.fill_(-.692935)
    stats = model.compute_head_stats(hidden, [-100] * 3)
    a, _ = model.start_stats(hidden)
    assert torch.equal(a, torch.full_like(a, 10000))
    assert torch.equal(stats[0], a)
    report = cal.solve_logit_bias_bisection(target_p0=target, a_no_bias_fp32=a, logz_doc_fp32=stats[0])
    model.b_to_self.fill_(report['stored_bias_fp32'])
    actual = start_prob_from_stats(model.compute_head_stats(hidden, [-100] * 3)).double()
    assert report['fixed_pool_mean_fp32'] == actual.mean().item()
    assert report['mean_slope_p_1_minus_p'] == (actual * (1 - actual)).mean().item()
    assert report['residual_fp32'] == abs(actual.mean().item() - target)
    assert report['fp32_within_tol'] == (report['residual_fp32'] <= 1e-7)
    # Independent enumeration of all possible rounded logits near the root.
    # At 10000 every output is a multiple of 2**-10; outside this interval
    # sigmoid is monotone and farther from all three targets.
    logits = torch.arange(-4096, 4097, dtype=torch.float32) / 1024
    best = (torch.sigmoid(logits).double() - target).abs().min().item()
    assert report['residual_fp32'] == best
    if target != .5:
        assert report['fp32_within_tol'] is False
