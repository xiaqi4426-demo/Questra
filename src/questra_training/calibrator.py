"""Two no-gradient passes fitting b_to_self on boundary-weighted fixed pools.

The second pool is sampled under b1. Its fit is not an on-policy guarantee for
b2; the optional re-rollout is a diagnostic, never the full C09 evaluation.
"""
import hashlib
import json
import math
import struct
from pathlib import Path
from itertools import accumulate

import torch

from questra_core.bundle import load_model_bundle, save_model_bundle
from questra_core.init_route_a import file_sha256
from questra_core.protocol import Event, EventKind, compile_model_events
from questra_data.validator import validate_dataset
from questra_sampling import RolloutPolicy, rollout, unit_ids

from .dataset import DatasetReader
from .param_groups import audit_param_groups, build_optimizer_param_groups

DEFAULT_LOCK = Path(__file__).resolve().parents[2] / "locks/c01_lock.json"


def _check_target(target_p0):
    if not 0.0 < target_p0 < 1.0:
        raise ValueError("target_p0 must be strictly between zero and one")


def solve_logit_bias_bisection(offsets_fp64=None, target_p0=0.20, *, tol=1e-7, max_iter=200,
                               a_no_bias_fp32=None, logz_doc_fp32=None):
    """Solve mean(sigmoid(x+b))=p0, then minimize the FP32 execution residual.

    Paired Core statistics preserve the rounding in (a + b) - logZ. Legacy
    offsets-only calls retain their original addition and neighbour search.
    Diagnostics use FP32 probabilities and FP64 averaging, without clamping.
    """
    _check_target(target_p0)
    if not math.isfinite(tol) or tol <= 0 or type(max_iter) is not int or max_iter < 1:
        raise ValueError("tol and max_iter must be positive and finite")
    paired = a_no_bias_fp32 is not None or logz_doc_fp32 is not None
    if paired:
        if a_no_bias_fp32 is None or logz_doc_fp32 is None:
            raise ValueError("provide both a_no_bias_fp32 and logz_doc_fp32")
        a32 = torch.as_tensor(a_no_bias_fp32, dtype=torch.float32).detach()
        z32 = torch.as_tensor(logz_doc_fp32, dtype=torch.float32, device=a32.device).detach()
        if (a32.ndim != 1 or z32.shape != a32.shape or not a32.numel()
                or not bool(torch.isfinite(a32).all() & torch.isfinite(z32).all())):
            raise ValueError("paired offsets must be nonempty finite one-dimensional pools of equal shape")
        x = a32.double().cpu() - z32.double().cpu()
    else:
        x = torch.as_tensor(offsets_fp64, dtype=torch.float64, device="cpu").detach()
        a32, z32 = x.float(), torch.zeros_like(x, dtype=torch.float32)
    if x.ndim != 1 or not x.numel() or not bool(torch.isfinite(x).all()):
        raise ValueError("offsets must be a nonempty finite one-dimensional pool")
    logit = math.log(target_p0) - math.log1p(-target_p0)
    lo, hi = logit - x.max().item(), logit - x.min().item()
    bracket = (lo, hi)
    if not all(map(math.isfinite, bracket)):
        raise ValueError("nonfinite bias bracket")
    bias = lo
    for _ in range(max_iter):
        if lo == hi:
            bias = lo
            break
        bias = lo / 2 + hi / 2  # also safe when hi-lo overflows
        mean = torch.sigmoid(x + bias).mean().item()
        if bias == lo or bias == hi:
            break
        # Refine beyond tol to identify the nearest FP32 neighbours reliably.
        if mean == target_p0:
            break
        if mean < target_p0:
            lo = bias
        else:
            hi = bias
    p64 = torch.sigmoid(x + bias)
    mean64 = p64.mean().item()
    if abs(mean64 - target_p0) > tol:
        raise ValueError("bisection did not converge within tol/max_iter/FP64 precision")
    rounded = torch.tensor(bias, dtype=torch.float32, device=a32.device)
    if not bool(torch.isfinite(rounded)) or not bool(torch.isfinite(a32).all()):
        raise ValueError("bias/offsets cannot be represented as finite FP32")
    candidates = [rounded, torch.nextafter(rounded, rounded.new_tensor(-math.inf)),
                  torch.nextafter(rounded, rounded.new_tensor(math.inf))]
    candidates = [b for b in candidates if bool(torch.isfinite(b))]

    def probabilities(b):
        # Keep Core's two separate FP32 operations, including their rounding.
        return torch.sigmoid((a32 + b) - z32).double()

    if paired:
        def from_ordered(bits):
            raw = bits ^ 0x80000000 if bits & 0x80000000 else (~bits & 0xffffffff)
            return rounded.new_tensor(struct.unpack("!f", struct.pack("!I", raw))[0])

        # Monotone search over *all finite FP32 biases*. At most 32 evaluations
        # find adjacent biases bracketing the target, even across long plateaus
        # caused by ULP(a) being much larger than ULP(b).
        lower, upper = 0x00800000, 0xff7fffff
        while upper - lower > 1:
            middle = (lower + upper) // 2
            if probabilities(from_ordered(middle)).mean().item() < target_p0:
                lower = middle
            else:
                upper = middle
        candidates.extend(from_ordered(i) for i in range(max(0x00800000, lower - 8),
                                                          min(0xff7fffff, upper + 8) + 1))
    stored = min(candidates, key=lambda b: abs(probabilities(b).mean().item() - target_p0))
    if not bool(torch.isfinite((a32 + stored) - z32).all()):
        raise ValueError("nonfinite FP32 calibrated logits")
    p32 = probabilities(stored).cpu()
    mean32 = p32.mean().item()
    q = torch.quantile(p32, torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)).tolist()
    return dict(boundary_count=x.numel(), target_p0=target_p0,
                bracket_lo_fp64=bracket[0], bracket_hi_fp64=bracket[1],
                solved_bias_fp64=bias, stored_bias_fp32=stored.item(),
                fixed_pool_mean_fp64=mean64, fixed_pool_mean_fp32=mean32,
                residual_fp64=abs(mean64 - target_p0), residual_fp32=abs(mean32 - target_p0),
                fp32_within_tol=abs(mean32 - target_p0) <= tol,
                mean_slope_p_1_minus_p=(p32 * (1 - p32)).mean().item(),
                p10=q[0], p50=q[1], p90=q[2])


def _files_sha256(root):
    return {p.relative_to(root).as_posix(): file_sha256(p)
            for p in sorted(root.rglob("*")) if p.is_file()}


def _parameter_bytes(parameter):
    return parameter.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _read_windows(dataset_dir):
    index = json.loads((dataset_dir / "calibration_window_ids.json").read_text())
    ids = index["window_ids"]
    if (index["source_split"] != "train_autonomous" or not isinstance(ids, list)
            or not all(isinstance(wid, str) for wid in ids) or len(ids) != len(set(ids))):
        raise ValueError("calibration IDs must be unique train_autonomous window IDs")
    reader = DatasetReader(dataset_dir, validate=False)  # Strict preflight is handled by the caller.
    try:
        rows = reader.load_documents("train_autonomous", ids)
    except KeyError as exc:
        raise ValueError("missing calibration windows") from exc
    if any(row["split"] != "train_autonomous" for row in rows):
        raise ValueError("wrong calibration split")
    return rows


def _rollout_pool(model, rows, *, m_max, s_win_max, seed, phase):
    policy = RolloutPolicy(phase, 1, m_max, s_win_max, seed, phase=phase, calibration=True)
    windows = rollout(model, rows, "main_only", policy).windows
    cuts = [b for w in windows for b in w.boundaries]
    eligible = [b for b in cuts if b.can_add_self]
    a = [b.start_projection for b in eligible]
    z = [b.logz_doc for b in eligible]
    totals = dict(boundary_count=len(cuts), capped_boundaries=len(cuts) - len(eligible),
                  entered_boundaries=sum(b.entered_self for b in eligible),
                  self_content_tokens=sum(len(b.main.content) for b in eligible if b.entered_self),
                  skipped_single_unit_windows=sum(not w.boundaries for w in windows),
                  probability_sum=math.fsum(b.p_start for b in eligible), eligible_boundaries=len(eligible))
    return [x - y for x, y in zip(a, z)], totals, a, z


@torch.no_grad()
def calibrate_b_to_self(bundle_2_5_dir, dataset_dir, output_bundle_3_dir, *, target_p0=0.20,
                        m_max, s_win_max, seed=20261206, c01_lock_path=None,
                        report_path=None, validate_dataset_strict=True,
                        eval_re_rollout_window_limit=0, device: str | torch.device | None = None):
    """Fit two pools and atomically publish #3; no optimizer or consumption cursor."""
    _check_target(target_p0)
    if type(eval_re_rollout_window_limit) is not int or eval_re_rollout_window_limit < 0:
        raise ValueError("eval_re_rollout_window_limit must be a nonnegative integer")
    source, dataset, output = map(lambda p: Path(p).resolve(),
                                   (bundle_2_5_dir, dataset_dir, output_bundle_3_dir))
    if (output.is_relative_to(source) or source.is_relative_to(output)
            or output.is_relative_to(dataset) or dataset.is_relative_to(output)):
        raise ValueError("output bundle must be separate from source bundle and dataset")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("#3 bundle destination is not empty")
    if report_path is not None:
        report_path = Path(report_path).resolve()
        if any(report_path.is_relative_to(root) for root in (source, dataset, output)):
            raise ValueError("report must be outside immutable bundles and dataset")
    if validate_dataset_strict:
        validation = validate_dataset(dataset, c01_lock_path=c01_lock_path or DEFAULT_LOCK)
        if not validation.ok:
            raise ValueError(f"dataset validation failed: {validation.issues}")
    source_hashes = _files_sha256(source)
    model, manifest = load_model_bundle(source)
    if not model.config.enable_gdn:
        raise ValueError("calibration requires enable_gdn=True")
    model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval()
    original = {name: _parameter_bytes(p).clone() for name, p in model.named_parameters()}
    parameter_hashes = {name: hashlib.sha256(data.numpy().tobytes()).hexdigest()
                        for name, data in original.items()}
    rows = _read_windows(dataset)
    pass1_offsets, pass1_a, pass1_z, skipped = [], [], [], 0
    with model.step_weight_cache():
        for row in rows:
            if row["n_units"] == 1:
                skipped += 1
                continue
            units = [unit_ids(u) for u in row["units"]]
            events = [Event(EventKind.WORLD_WRITE, u) for u in units]
            sequence = compile_model_events(events, model.config, is_doc_end=row["is_doc_end"])
            cut_indices = [n - 1 for n in accumulate(map(len, units[:-1]))]
            a, z = model.forward_packed(sequence, calibration_rows=cut_indices)
            pass1_offsets.extend((a.double() - z.double()).tolist())
            pass1_a.extend(a.tolist())
            pass1_z.extend(z.tolist())
    if not pass1_offsets:
        raise ValueError("M1 must be positive: calibration has no internal boundaries")
    def solve(offsets, a, z):
        return solve_logit_bias_bisection(offsets, target_p0,
            a_no_bias_fp32=torch.tensor(a, dtype=torch.float32, device=model.device),
            logz_doc_fp32=torch.tensor(z, dtype=torch.float32, device=model.device))

    pass1 = solve(pass1_offsets, pass1_a, pass1_z)
    b1 = pass1["stored_bias_fp32"]
    model.b_to_self.fill_(b1)
    offsets, counts, pass2_a, pass2_z = _rollout_pool(model, rows, m_max=m_max, s_win_max=s_win_max,
                                   seed=seed, phase="calibration_pass2")
    if not offsets:
        raise ValueError("M2 must be positive when M1 > 0")
    pass2 = solve(offsets, pass2_a, pass2_z)
    model.b_to_self.fill_(pass2["stored_bias_fp32"])
    report = dict(
        target_p0=target_p0, seed=seed, m_max=m_max, s_win_max=s_win_max,
        calibration_window_ids=[row["window_id"] for row in rows],
        calibration_world_tokens=sum(row["n_world_tokens"] for row in rows),
        dataset_manifest_sha256=file_sha256(dataset / "dataset_manifest.json"),
        source_manifest_sha256=source_hashes["manifest.json"],
        source_files_sha256=source_hashes, source_parameter_bytes_sha256=parameter_hashes,
        validate_dataset_strict=validate_dataset_strict, pass1=pass1, pass2=pass2,
        M1=len(pass1_offsets), M2=len(offsets), skipped_single_unit_windows=skipped,
        pool_policy_bias_b1=b1, solved_bias_fp64=pass2["solved_bias_fp64"],
        stored_bias_fp32=pass2["stored_bias_fp32"],
        fixed_pool_mean_at_b2_fp64=pass2["fixed_pool_mean_fp64"],
        fixed_pool_mean_at_b2_fp32=pass2["fixed_pool_mean_fp32"],
        fp32_within_tol=pass2["fp32_within_tol"],
        pass2_counts=counts,
        pass2_eligible_mean_under_b1=counts["probability_sum"] / len(offsets),
        pass2_eligible_enter_rate_under_b1=counts["entered_boundaries"] / len(offsets),
        pass2_all_boundary_enter_rate_under_b1=counts["entered_boundaries"] / counts["boundary_count"],
        eval_re_rollout_window_limit=eval_re_rollout_window_limit,
        diagnostic_on_policy_mean_at_b2=None, c09_full_eval_complete=False,
        autonomous_step=0, cum_world_tokens=0,
    )
    if eval_re_rollout_window_limit:
        diagnostic_offsets, diagnostic, _, _ = _rollout_pool(
            model, rows[:eval_re_rollout_window_limit], m_max=m_max, s_win_max=s_win_max,
            seed=seed, phase="calibration_diagnostic")
        report["diagnostic_counts"] = diagnostic
        report["diagnostic_on_policy_mean_at_b2"] = (
            diagnostic["probability_sum"] / len(diagnostic_offsets) if diagnostic_offsets else None)
    for name, p in model.named_parameters():
        if name != "b_to_self" and not torch.equal(original[name], _parameter_bytes(p)):
            raise RuntimeError(f"calibration mutated protected parameter: {name}")
    if model.b_to_self.item() != pass2["stored_bias_fp32"]:
        raise RuntimeError("rollout mutated calibrated b_to_self")
    if _files_sha256(source) != source_hashes:
        raise RuntimeError("source #2.5 bundle changed during calibration")
    model.to(device="cpu", dtype=torch.float32)
    model.b_to_self.requires_grad_(True)
    model.vocab_reserved.requires_grad_(False)
    groups = build_optimizer_param_groups(model, "autonomous")
    audit = audit_param_groups(model, groups, "autonomous")
    report["autonomous_active_group_count"] = audit["active_group_count"]
    report["protected_parameters_unchanged"] = True
    report["source_bundle_unchanged"] = True
    source_metadata = json.loads((source / "init_metadata.json").read_text())
    metadata = dict(starting_point="#3", source_starting_point=source_metadata.get("starting_point", source.name),
                    source_manifest_sha256=source_hashes["manifest.json"],
                    autonomous_step=0, cum_world_tokens=0,
                    calibration_report_summary={key: report[key] for key in (
                        "M1", "M2", "target_p0", "pool_policy_bias_b1", "solved_bias_fp64",
                        "stored_bias_fp32", "fixed_pool_mean_at_b2_fp64", "fixed_pool_mean_at_b2_fp32",
                        "diagnostic_on_policy_mean_at_b2", "c09_full_eval_complete")})
    save_model_bundle(output, model, base_metadata=manifest["base_model"], init_metadata=metadata,
                      tokenizer_plain_path=source / "tokenizer_plain.json",
                      param_group_map=audit["param_group_map"])
    if _files_sha256(source) != source_hashes:
        raise RuntimeError("source #2.5 bundle changed during export")
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return report
