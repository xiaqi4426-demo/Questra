"""The ten hard dataset acceptance rules in data contract v1.0."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .constants import (
    BASE_MODEL_HF_REVISION, BASE_MODEL_REPO_ID, CONTRACT_VERSION, CONTROL_TOKEN_IDS,
    CULTIVATION_SUB_BUCKETS, DOCUMENT_SPLITS, EVAL_SPLITS, NATURAL_FINISH_REASONS,
    PLAIN_TOKEN_ID_MAX, PLAIN_VOCAB_SIZE, PROBE_TYPES, R2_PREFIX_ARTIFACTS_BASE,
    SNAPSHOT_STATUSES, TRAIN_SPLITS, V_DOC_SIZE, WORLD_WINDOW_MAX_TOKENS,
    WORLD_WINDOW_MAX_TOKENS_DOC_END,
)
from .ledger import IdentityLedger, logical_group
from .plain_tokenizer import PlainTokenizer, sha256_bytes, sha256_file
from .schemas import (
    CAPABILITY_PROBES_SCHEMA, DEMONSTRATIONS_SCHEMA, DOCUMENTS_SCHEMA, EVAL_CASES_SCHEMA,
    _nullability_errors, validate_arrow_schema,
)


@dataclass
class ValidationIssue:
    rule: str
    location: str
    message: str


@dataclass
class ValidationReport:
    ok: bool
    issues: list[ValidationIssue]
    stats: dict[str, Any]


def validate_dataset(
    dataset_dir: Path, ledger_path: Path | None = None,
    c01_lock_path: Path | None = None,
    calibration_tolerance_ratio: float | None = None,
) -> ValidationReport:
    dataset_dir = Path(dataset_dir)
    issues: list[ValidationIssue] = []
    stats: dict[str, Any] = {}

    def check(condition, rule, location, message):
        if not condition:
            issues.append(ValidationIssue(str(rule), location, message))
        return bool(condition)

    def report():
        return ValidationReport(not issues, issues, stats)

    def read_json(relative, rule):
        try:
            data = json.loads((dataset_dir / relative).read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data
        except (OSError, ValueError) as exc:
            check(False, rule, relative, str(exc))
            return None

    manifest = read_json("dataset_manifest.json", 1)
    if manifest is None:
        return report()

    # Validate the untrusted JSON shape once; downstream code uses these types.
    required = {
        "contract_version": str, "dataset_version": str, "created_at_utc": str,
        "base_model": dict, "base_model.repo_id": str, "base_model.hf_revision": str,
        "base_model.snapshot_status": str, "base_model.files": dict,
        "base_model.r2_snapshot_prefix": (str, type(None)),
        "provenance": dict, "tokenizer": dict, "tokenizer.plain_file": str,
        "tokenizer.plain_sha256": str, "tokenizer.unicode_normalization": str,
        "tokenizer.plain_token_id_max": int, "tokenizer.v_doc_size": int,
        "tokenizer.control_token_ids": dict, "joint_calibration": dict,
        "joint_calibration.world_window_max_tokens": int,
        "joint_calibration.world_window_max_tokens_doc_end": int,
        "joint_calibration.M_max": int, "joint_calibration.S_win_max": int,
        "joint_calibration.cold_start_delta_W_nats_per_token": (int, float),
        "joint_calibration.cold_start_screening_summary": dict,
        "splits_summary": dict, "core_letter_audit": dict, "files_sha256": dict,
    }
    for key in ("seg_rule_version", "id_rule_version", "git_commit",
                "python_version", "tokenizers_version", "pyarrow_version"):
        required[f"provenance.{key}"] = str
    shape_ok = True
    for dotted, dtype in required.items():
        value = manifest
        for key in dotted.split("."):
            value = value.get(key) if isinstance(value, dict) and key in value else ...
        shape_ok &= check(value is not ... and isinstance(value, dtype)
                          and not (isinstance(value, bool) and dtype is int),
                          1, dotted, "required field missing or wrong JSON type")
    if not shape_ok:
        return report()
    base, tok, joint = (manifest[key] for key in ("base_model", "tokenizer", "joint_calibration"))
    for location, actual, expected in (
        ("contract_version", manifest["contract_version"], CONTRACT_VERSION),
        ("base_model.repo_id", base["repo_id"], BASE_MODEL_REPO_ID),
        ("base_model.hf_revision", base["hf_revision"], BASE_MODEL_HF_REVISION),
        ("tokenizer.plain_file", tok["plain_file"], "tokenizer_plain.json"),
        ("tokenizer.unicode_normalization", tok["unicode_normalization"], "NFC"),
        ("tokenizer.plain_token_id_max", tok["plain_token_id_max"], PLAIN_TOKEN_ID_MAX),
        ("tokenizer.v_doc_size", tok["v_doc_size"], V_DOC_SIZE),
        ("tokenizer.control_token_ids", tok["control_token_ids"], CONTROL_TOKEN_IDS),
        ("joint_calibration.world_window_max_tokens", joint["world_window_max_tokens"],
         WORLD_WINDOW_MAX_TOKENS),
        ("joint_calibration.world_window_max_tokens_doc_end", joint["world_window_max_tokens_doc_end"],
         WORLD_WINDOW_MAX_TOKENS_DOC_END),
    ):
        check(actual == expected, 1, location, f"expected {expected!r}, got {actual!r}")
    check(base["snapshot_status"] in SNAPSHOT_STATUSES, 1, "base_model.snapshot_status",
          "unknown snapshot status")
    check(joint["M_max"] >= 1 and joint["S_win_max"] >= 0, 1, "joint_calibration",
          "M_max must be positive and S_win_max nonnegative")
    check(math.isfinite(joint["cold_start_delta_W_nats_per_token"]), 1, "joint_calibration",
          "screening threshold must be finite")
    base_files = base["files"]
    for name, metadata in base_files.items():
        valid_meta = (
            isinstance(metadata, dict) and type(metadata.get("size_bytes")) is int
            and metadata["size_bytes"] >= 0 and isinstance(metadata.get("sha256"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"]))
            and isinstance(metadata.get("verified"), bool)
        )
        check(valid_meta, 1, f"base_model.files.{name}", "invalid base file metadata")
    if base["snapshot_status"] == "metadata_locked":
        check(base["r2_snapshot_prefix"] is None, 1, "base_model.r2_snapshot_prefix",
              "metadata_locked must have null r2_snapshot_prefix")
    elif base["snapshot_status"] == "snapshot_verified":
        expected_prefix = f"{R2_PREFIX_ARTIFACTS_BASE}/{base['hf_revision']}/original/"
        check(bool(base_files)
              and all(isinstance(meta, dict) and meta.get("verified") is True for meta in base_files.values())
              and base["r2_snapshot_prefix"] == expected_prefix,
              1, "base_model", "incomplete verified snapshot or mismatched r2_snapshot_prefix")

    if c01_lock_path is not None:
        try:
            lock = json.loads(Path(c01_lock_path).read_text(encoding="utf-8"))
            lock_base, lock_tok = lock["base_model"], lock["tokenizer"]
            check(base == lock_base, 1, "c01_lock.base_model",
                  "manifest base_model must match C01 lock exactly (no self-upgraded snapshot_status or extra files)")
            check(tok["plain_sha256"] == lock_tok["plain_sha256"], 1,
                  "c01_lock.plain_sha256", "manifest tokenizer.plain_sha256 differs from C01 lock")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            check(False, 1, "c01_lock", f"cannot verify C01 lock: {exc}")

    def local_path(relative):
        path = dataset_dir / relative
        if not path.resolve().is_relative_to(dataset_dir.resolve()):
            raise ValueError("file path escapes dataset directory")
        return path

    files = manifest["files_sha256"]
    parquet_paths = sorted(path for root in ("documents", "demonstrations", "eval")
                           for path in (dataset_dir / root).rglob("*.parquet"))
    actual_parquet = {path.relative_to(dataset_dir).as_posix() for path in parquet_paths}
    listed_parquet = {name for name in files if name.endswith(".parquet")
                      and name.split("/")[0] in {"documents", "demonstrations", "eval"}}
    check(actual_parquet == listed_parquet, 1, "files_sha256",
          f"Parquet inventory differs: unlisted={sorted(actual_parquet - listed_parquet)}, "
          f"missing={sorted(listed_parquet - actual_parquet)}")
    for name in ("tokenizer_plain.json", "calibration_window_ids.json", "val_probe_ids.json"):
        check(name in files, 1, "files_sha256", f"missing required file: {name}")
    for name, digest in files.items():
        try:
            check(sha256_file(local_path(name)) == digest, 1, name, "SHA-256 mismatch")
        except (OSError, ValueError) as exc:
            check(False, 1, name, str(exc))
    try:
        tokenizer_path = local_path(tok["plain_file"])
        check(sha256_file(tokenizer_path) == tok["plain_sha256"], 1,
              "tokenizer.plain_sha256", "plain tokenizer hash mismatch")
        tokenizer = PlainTokenizer(tokenizer_path)
    except Exception as exc:
        # The Rust tokenizer also raises its own exception type for invalid JSON.
        check(False, 2, "tokenizer_plain.json", f"cannot load plain tokenizer: {exc}")
        return report()

    layouts = {
        "documents": ("documents", DOCUMENTS_SCHEMA),
        "demonstrations": ("demonstrations", DEMONSTRATIONS_SCHEMA),
        "capability_probes": ("eval/capability_probes", CAPABILITY_PROBES_SCHEMA),
        "eval_cases": ("eval/eval_cases", EVAL_CASES_SCHEMA),
    }
    tables = {name: [] for name in layouts}
    for name, (directory, schema) in layouts.items():
        shards = sorted((dataset_dir / directory).rglob("*.parquet"))
        check(bool(shards), 2, directory, "no Parquet shards")
        for path in shards:
            location = path.relative_to(dataset_dir).as_posix()
            if name == "documents":
                check(path.parent.parent == dataset_dir / "documents"
                      and path.parent.name in DOCUMENT_SPLITS, 4, location, "invalid physical split")
            if name == "demonstrations":
                check(path.parent == dataset_dir / "demonstrations/train_cold_start", 8,
                      location, "demonstrations must be in train_cold_start")
            try:
                table = pq.ParquetFile(path).read()
                errors = validate_arrow_schema(table.schema, schema, location)
                for error in errors:
                    check(False, 2, location, error)
                if errors:
                    continue
                for index, row in enumerate(table.to_pylist()):
                    row_location = f"{location}[{index}]"
                    errors = [error for field in schema for error in
                              _nullability_errors(row[field.name], field, row_location + "." + field.name)]
                    if errors:
                        for error in errors:
                            check(False, 2, row_location, error)
                        continue
                    row["_location"] = row_location
                    row["_physical_split"] = path.parent.name
                    tables[name].append(row)
            except (OSError, ValueError) as exc:
                check(False, 2, location, f"cannot read Parquet: {exc}")
    for path in actual_parquet:
        check(any(path.startswith(directory + "/") for directory, _ in layouts.values()),
              2, path, "unknown Parquet table")
    stats.update({name: len(rows) for name, rows in tables.items()})
    docs, demos, probes, cases = (tables[name] for name in layouts)

    def segment(segment, location, self_segment=False):
        text_key, ids_key, count_key = (("self_text_utf8", "self_token_ids", "n_self_tokens")
                                        if self_segment else ("text_utf8", "token_ids", "n_tokens"))
        data, ids = segment[text_key], segment[ids_key]
        check(bool(ids) and all(type(tid) is int and 0 <= tid < PLAIN_VOCAB_SIZE for tid in ids),
              2, location, "content IDs must be nonempty and strictly within [0, 151643)")
        check(segment[count_key] == len(ids), 2, location, "token count differs from token_ids")
        if not self_segment:
            check(segment["utf8_bytes"] == len(data), 2, location, "UTF-8 byte count differs")
        try:
            text = data.decode("utf-8", errors="strict")
            check(tokenizer.normalize_text(text) == text, 2, location, "text is not LF + NFC canonical")
            check(tokenizer.encode_plain(text) == ids, 2, location, "encode_plain does not reproduce IDs")
        except (UnicodeError, ValueError) as exc:
            check(False, 2, location, str(exc))

    def units_equivalence(units, location):
        check(bool(units), 3, location, "units must be nonempty")
        check([u["unit_id"] for u in units] == list(range(len(units))),
              3, location, "unit_id must be continuous from zero")
        try:
            texts = [unit["text_utf8"].decode("utf-8", errors="strict") for unit in units]
            tokenizer.verify_units_equivalence("".join(texts), texts)
        except (UnicodeError, ValueError) as exc:
            check(False, 3, location, str(exc))

    for row in docs + probes + cases:
        key = "units" if "units" in row else "prefix_units"
        for i, unit in enumerate(row[key]):
            segment(unit, f"{row['_location']}.{key}[{i}]")
        units_equivalence(row[key], row["_location"] + "." + key)
        for key in ("reference_continuation", "good_continuation", "bad_continuation"):
            if row.get(key) is not None:
                segment(row[key], row["_location"] + "." + key)
    for row in demos:
        for i, insertion in enumerate(row["insertions"]):
            segment(insertion, f"{row['_location']}.insertions[{i}]", True)

    # Ordinary docs group by document_id; core exposures group by nested core_letter_audit.window_ids.
    by_window_id = {row["window_id"]: row for row in docs}
    grouped_ordinary = defaultdict(list)
    for row in docs:
        if not row["is_core_letter"]:
            grouped_ordinary[row["document_id"]].append(row)
    audit = manifest["core_letter_audit"]
    audit_ids = audit.get("window_ids", [])
    audit_splits = audit.get("splits", [])
    nested_ids = (
        isinstance(audit_ids, list)
        and all(isinstance(group, list) and bool(group) and all(isinstance(wid, str) for wid in group)
                for group in audit_ids)
    )
    valid_splits = isinstance(audit_splits, list) and all(isinstance(split, str) for split in audit_splits)
    core_exposures = []
    if nested_ids:
        for group in audit_ids:
            exposure = [by_window_id[wid] for wid in group if wid in by_window_id]
            if len(exposure) == len(group):
                core_exposures.append(sorted(exposure, key=lambda row: row["window_index"]))
    for document_id, rows in grouped_ordinary.items():
        exposures = [sorted(rows, key=lambda row: row["window_index"])]
        for exposure in exposures:
            location = f"document:{document_id} windows:{[r['window_id'] for r in exposure]}"
            total = exposure[0]["total_windows"]
            check(total >= 1 and [row["window_index"] for row in exposure] == list(range(total))
                  and all(row["total_windows"] == total for row in exposure),
                  3, location, "window_index must cover 0..total_windows-1 exactly once")
            units = [unit for row in exposure for unit in row["units"]]
            data = b"".join(unit["text_utf8"] for unit in units)
            check(all(row["doc_canonical_utf8_bytes"] == len(data) >= 1
                      and row["doc_canonical_sha256"] == sha256_bytes(data) for row in exposure),
                  3, location, "reconstructed document differs from pre-split SHA-256/byte length")
            try:
                tokenizer.verify_units_equivalence(data.decode("utf-8"),
                                                   [unit["text_utf8"].decode("utf-8") for unit in units])
            except (UnicodeError, ValueError) as exc:
                check(False, 3, location, str(exc))
    for exposure in core_exposures:
        document_id = exposure[0]["document_id"]
        location = f"core_document:{document_id} windows:{[r['window_id'] for r in exposure]}"
        total = exposure[0]["total_windows"]
        check(total >= 1 and [row["window_index"] for row in exposure] == list(range(total))
              and all(row["total_windows"] == total for row in exposure),
              3, location, "window_index must cover 0..total_windows-1 exactly once")
        units = [unit for row in exposure for unit in row["units"]]
        data = b"".join(unit["text_utf8"] for unit in units)
        check(all(row["doc_canonical_utf8_bytes"] == len(data) >= 1
                  and row["doc_canonical_sha256"] == sha256_bytes(data) for row in exposure),
              3, location, "reconstructed document differs from pre-split SHA-256/byte length")
        try:
            tokenizer.verify_units_equivalence(data.decode("utf-8"),
                                               [unit["text_utf8"].decode("utf-8") for unit in units])
        except (UnicodeError, ValueError) as exc:
            check(False, 3, location, str(exc))

    window_ids = [row["window_id"] for row in docs]
    check(len(window_ids) == len(set(window_ids)), 4, "documents", "duplicate global window_id")
    for row in docs:
        location, units = row["_location"], row["units"]
        tokens = sum(len(unit["token_ids"]) for unit in units)
        n_bytes = sum(len(unit["text_utf8"]) for unit in units)
        check(row["n_units"] == len(units) >= 1 and row["n_world_tokens"] == tokens
              and row["utf8_bytes"] == n_bytes >= 1, 4, location, "window counters differ from units")
        limit = WORLD_WINDOW_MAX_TOKENS_DOC_END if row["is_doc_end"] else WORLD_WINDOW_MAX_TOKENS
        check(1 <= tokens <= limit, 4, location, f"world token length must be 1..{limit}")
        check(row["is_doc_end"] == (row["window_index"] == row["total_windows"] - 1),
              4, location, "is_doc_end disagrees with final window index")
        check(row["split"] in DOCUMENT_SPLITS and row["split"] == row["_physical_split"],
              4, location, "split differs from physical directory")

    for key, rows in (("family_id", docs + probes + cases), ("doc_canonical_sha256", docs)):
        groups = defaultdict(set)
        for row in rows:
            groups[row[key]].add(logical_group(row["split"]))
        for identity, splits in groups.items():
            check(len(splits) == 1, 5, key + ":" + identity,
                  f"identity crosses logical groups: {sorted(splits)}")
    ledger_reference = None
    if ledger_path is None:
        reference = manifest.get("identity_ledger_file", manifest.get("identity_ledger"))
        if isinstance(reference, dict):
            reference = reference.get("file", reference.get("path"))
        if reference is None:
            reference = next((name for name in ("identity_ledger.jsonl", "identity_ledger.parquet")
                              if name in files), None)
        ledger_reference = reference
        if reference is not None:
            try:
                ledger_path = local_path(reference)
            except (TypeError, ValueError) as exc:
                check(False, 5, "identity_ledger", str(exc))
    if ledger_path is None:
        check(False, 5, "identity_ledger", "missing required global identity ledger")
    else:
        try:
            ledger_file = Path(ledger_path)
            inside_dataset = False
            in_files = ledger_reference in files if ledger_reference is not None else False
            try:
                rel = ledger_file.resolve().relative_to(dataset_dir.resolve()).as_posix()
                inside_dataset = True
                in_files = in_files or (rel in files)
            except ValueError:
                inside_dataset = False
            if inside_dataset:
                check(in_files, 5, "identity_ledger",
                      "in-package identity ledger must be covered by files_sha256")
            ledger = IdentityLedger.load(ledger_file)
            for conflict in ledger.find_conflicts():
                check(False, 5, "identity_ledger", conflict)
            registered = {(r.document_id, r.family_id, r.doc_canonical_sha256, r.split)
                          for r in ledger.records}
            ledger_family_groups = defaultdict(set)
            for rec in ledger.records:
                ledger_family_groups[rec.family_id].add(logical_group(rec.split))
            for row in docs:
                check(tuple(row[key] for key in ("document_id", "family_id", "doc_canonical_sha256", "split"))
                      in registered, 5, row["_location"], "document identity missing from ledger")
            for row in probes + cases:
                existing_groups = ledger_family_groups.get(row["family_id"], set())
                eval_group = logical_group(row["split"])
                check(not (existing_groups - {eval_group}), 5, row["_location"],
                      f"eval family_id {row['family_id']} collides with ledger groups {sorted(existing_groups)}")
        except (OSError, ValueError, TypeError) as exc:
            check(False, 5, "identity_ledger", str(exc))

    ordinary = [row for row in docs if not row["is_core_letter"] and row["split"] in TRAIN_SPLITS]
    pairs = [(row["document_id"], row["window_index"]) for row in ordinary]
    check(len(pairs) == len(set(pairs)), 6, "documents/TRAIN", "duplicate ordinary (document_id, window_index)")
    ordinary_sha_to_doc = defaultdict(set)
    ordinary_splits = defaultdict(set)
    for row in ordinary:
        ordinary_splits[row["document_id"]].add(row["_physical_split"])
        ordinary_sha_to_doc[row["doc_canonical_sha256"]].add(row["document_id"])
    for digest, doc_ids in ordinary_sha_to_doc.items():
        check(len(doc_ids) == 1, 6, f"doc_canonical_sha256:{digest}",
              f"duplicate canonical document content in TRAIN under multiple document_ids: {sorted(doc_ids)}")
    for document_id, splits in ordinary_splits.items():
        check(len(splits) == 1, 6, "document:" + document_id,
              "ordinary document spans both physical TRAIN splits")
    core = [row for row in docs if row["is_core_letter"]]
    audit_sha = audit.get("doc_canonical_sha256")
    if isinstance(audit_sha, str):
        non_core_with_mother_sha = [
            row["window_id"] for row in docs
            if row["doc_canonical_sha256"] == audit_sha and not row["is_core_letter"]
        ]
        check(not non_core_with_mother_sha, 6, "core_letter",
              f"core letter content appears outside is_core_letter=True: {non_core_with_mother_sha}")
    check(nested_ids, 6, "core_letter_audit.window_ids",
          "must be nested per-exposure window_id lists [[exp0_w0, ...], [exp1_w0, ...]]")
    check(valid_splits, 6, "core_letter_audit.splits", "expected split names")
    check(len(core_exposures) == 2 and all(row["split"] in TRAIN_SPLITS for row in core),
          6, "core_letter", "must have exactly two TRAIN exposures and zero validation exposures")
    check(audit.get("exposure_count") == 2, 6, "core_letter_audit", "exposure_count must be 2")
    for key in ("document_id", "family_id", "doc_canonical_sha256"):
        check(bool(core) and all(row[key] == audit.get(key) for row in core),
              6, "core_letter_audit." + key, "core identity differs from audited mother document")
    if nested_ids and valid_splits:
        check(len(audit_ids) == 2 and len(audit_splits) == 2, 6, "core_letter_audit",
              "window_ids and splits must each list exactly 2 exposures")
        flat_audit_ids = [wid for group in audit_ids for wid in group]
        check(len(flat_audit_ids) == len(set(flat_audit_ids)), 6, "core_letter_audit.window_ids",
              "reused core window IDs across exposures")
        check(set(flat_audit_ids) == {row["window_id"] for row in core}, 6,
              "core_letter_audit.window_ids", "audited window IDs differ from core_letter rows")
        for group, declared_split in zip(audit_ids, audit_splits):
            group_rows = [by_window_id[wid] for wid in group if wid in by_window_id]
            check(len(group_rows) == len(group) and all(row["split"] == declared_split for row in group_rows),
                  6, "core_letter_audit", "audited exposure windows/splits differ")
    for exposure in core_exposures:
        check([row["window_index"] for row in exposure] == list(range(exposure[0]["total_windows"]))
              and all(row["total_windows"] == exposure[0]["total_windows"] for row in exposure),
              6, "core_letter", "incomplete core exposure")
    check(len({row["window_id"] for row in core}) == len(core), 6, "core_letter", "reused core window IDs")

    def selected_ids(data, key, split):
        ids = data[key]
        if not isinstance(ids, list) or not all(isinstance(wid, str) for wid in ids):
            raise ValueError(f"{key} must be a list of window IDs")
        available = {row["window_id"]: row for row in docs if row["split"] == split}
        check(len(ids) == len(set(ids)) and set(ids) <= available.keys(), 7, key,
              f"IDs must be unique and all in {split}")
        return [available[wid] for wid in ids if wid in available]

    calibration = read_json("calibration_window_ids.json", 7)
    if calibration is not None:
        try:
            check(calibration["source_split"] == "train_autonomous", 7, "calibration_window_ids.json",
                  "source_split must be train_autonomous")
            selected = selected_ids(calibration, "window_ids", "train_autonomous")
            actual = sum(row["n_world_tokens"] for row in selected)
            target = calibration["target_world_tokens"]
            check(type(target) is int and target >= 1, 7, "calibration_window_ids.json", "target must be positive")
            check(actual == calibration["actual_world_tokens"], 7, "calibration_window_ids.json",
                  "actual_world_tokens differs from selected windows")
            declared_tol = calibration.get("target_world_tokens_tolerance")
            if declared_tol is not None:
                valid_tol = type(declared_tol) is int and 0 <= declared_tol <= WORLD_WINDOW_MAX_TOKENS
                check(valid_tol, 7, "calibration_window_ids.json",
                      f"target_world_tokens_tolerance must be an int within 0..{WORLD_WINDOW_MAX_TOKENS}")
                tolerance = declared_tol if valid_tol else WORLD_WINDOW_MAX_TOKENS
            elif calibration_tolerance_ratio is not None:
                tolerance = max(WORLD_WINDOW_MAX_TOKENS, int(target * calibration_tolerance_ratio))
            else:
                tolerance = WORLD_WINDOW_MAX_TOKENS
            check(abs(actual - target) <= tolerance, 7, "calibration_window_ids.json", "target token budget missed")
            counts = Counter()
            for row in selected:
                counts[row["primary_bucket"]] += row["n_world_tokens"]
            ratios = calibration["bucket_token_ratios"]
            check(set(ratios) == set(map(str, range(5))) and all(
                math.isfinite(ratios[str(bucket)])
                and abs(ratios[str(bucket)] - (counts[bucket] / actual if actual else 0)) <= 1e-6
                for bucket in range(5)), 7, "calibration_window_ids.json", "bucket_token_ratios differ")
            auto_rows = [row for row in docs if row["split"] == "train_autonomous"]
            auto_total = sum(row["n_world_tokens"] for row in auto_rows)
            if auto_total > 0 and actual > 0:
                auto_counts = Counter()
                for row in auto_rows:
                    auto_counts[row["primary_bucket"]] += row["n_world_tokens"]
                max_auto_window = max(row["n_world_tokens"] for row in auto_rows)
                declared_ratio_tol = calibration.get("bucket_ratio_tolerance")
                if declared_ratio_tol is not None:
                    valid_ratio_tol = (
                        isinstance(declared_ratio_tol, (int, float))
                        and not isinstance(declared_ratio_tol, bool)
                        and math.isfinite(declared_ratio_tol) and 0 <= declared_ratio_tol <= 0.05
                    )
                    check(valid_ratio_tol, 7, "calibration_window_ids.json",
                          "bucket_ratio_tolerance must be finite within 0..0.05")
                    ratio_tol = float(declared_ratio_tol) if valid_ratio_tol else 0.02
                else:
                    ratio_tol = min(max(max_auto_window / actual, 0.02), 0.05)
                check(all(
                    abs(ratios[str(bucket)] - (auto_counts[bucket] / auto_total)) <= ratio_tol
                    for bucket in range(5)
                ), 7, "calibration_window_ids.json",
                      "bucket_token_ratios do not align with train_autonomous bucket proportions")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            check(False, 7, "calibration_window_ids.json", f"invalid calibration index: {exc}")
    val_index = read_json("val_probe_ids.json", 7)
    if val_index is not None:
        try:
            check(val_index["source_split"] == "val_dev", 7, "val_probe_ids.json", "source_split must be val_dev")
            checkpoint = selected_ids(val_index, "checkpoint_slice_window_ids", "val_dev")
            human = selected_ids(val_index, "human_read_window_ids", "val_dev")
            check(sum(row["n_units"] - 1 for row in checkpoint) == val_index["checkpoint_slice_n_boundaries"],
                  7, "val_probe_ids.json", "checkpoint boundary count differs")
            check(set(range(5)) <= {row["primary_bucket"] for row in human}, 7, "val_probe_ids.json",
                  "human read probes must cover all five buckets")
        except (KeyError, TypeError, ValueError) as exc:
            check(False, 7, "val_probe_ids.json", f"invalid validation index: {exc}")

    cold = {row["window_id"]: row for row in docs if row["_physical_split"] == "train_cold_start"}
    demo_ids = [row["window_id"] for row in demos]
    check(len(demo_ids) == len(set(demo_ids)) and set(demo_ids) == set(cold),
          8, "demonstrations", "window IDs must be unique and exactly equal cold-start documents")
    for row in demos:
        insertions = row["insertions"]
        location = row["_location"]
        total = sum(item["n_self_tokens"] for item in insertions)
        check(row["n_insertions"] == len(insertions) and row["total_self_tokens"] == total
              and 0 <= total <= joint["S_win_max"], 8, location, "insertion count or window Self budget differs")
        positions = [item["after_unit_id"] for item in insertions]
        document = cold.get(row["window_id"])
        check(positions == sorted(set(positions)) and document is not None
              and all(0 <= position <= document["n_units"] - 2 for position in positions),
              8, location, "insertion cuts must be strictly increasing legal internal boundaries")
        for item in insertions:
            check(1 <= item["n_self_tokens"] <= joint["M_max"]
                  and 0 <= item["unsupervised_prefix_tokens"] < item["n_self_tokens"],
                  8, location, "invalid Self length or unsupervised prefix")
            check(item["finish_reason"] in NATURAL_FINISH_REASONS, 8, location, "Self was not naturally finished")
            check(item["screening_n_tokens"] >= 1 and math.isfinite(item["screening_base_nll_sum"])
                  and math.isfinite(item["screening_cand_nll_sum"]), 8, location, "invalid screening statistics")

    for rows, id_key in ((probes, "probe_id"), (cases, "case_id")):
        ids = [row[id_key] for row in rows]
        check(len(ids) == len(set(ids)), 9, id_key, "duplicate evaluation ID")
        cont_fields = ("reference_continuation",) if id_key == "probe_id" else ("good_continuation", "bad_continuation")
        for row in rows:
            check(row["split"] in EVAL_SPLITS, 9, row["_location"], "evaluation split must be val_dev or val_confirm")
            if id_key == "probe_id":
                check(row["probe_type"] in PROBE_TYPES, 9, row["_location"], "invalid probe_type")
            limit = row["max_gen_tokens"]
            required_limit = id_key == "probe_id" or row["good_continuation"] is None
            check((limit is not None and limit >= 1) if required_limit else (limit is None or limit >= 1),
                  9, row["_location"], "max_gen_tokens must be positive when required/present")
            try:
                prefix_text = b"".join(u["text_utf8"] for u in row["prefix_units"]).decode("utf-8")
                prefix_ids = [tid for u in row["prefix_units"] for tid in u["token_ids"]]
                for field in cont_fields:
                    cont = row[field]
                    if cont is None:
                        continue
                    combined = prefix_text + cont["text_utf8"].decode("utf-8")
                    check(tokenizer.normalize_text(combined) == combined
                          and tokenizer.encode_plain(combined) == prefix_ids + cont["token_ids"],
                          9, f"{row['_location']}.{field}",
                          "prefix + continuation seam changes NFC normalization or tokenization")
            except (UnicodeDecodeError, ValueError) as exc:
                check(False, 9, row["_location"], f"invalid eval seam encoding: {exc}")
    by_case = {row["case_id"]: row for row in cases}
    for row in cases:
        good, bad = row["good_continuation"], row["bad_continuation"]
        check((good is None) == (bad is None), 9, row["_location"], "good/bad continuations must be paired")
        if good is not None and bad is not None:
            check(good["token_ids"] != bad["token_ids"], 9, row["_location"], "good/bad continuation IDs are identical")
        mother = by_case.get(row["mother_case_id"])
        check(mother is not None and mother["mother_case_id"] == mother["case_id"]
              and mother["split"] == row["split"] and mother["family_id"] == row["family_id"],
              9, row["_location"], "mother_case_id must directly reference a same-split, same-family root")

    for row in docs:
        bucket, sub = row["primary_bucket"], row["sub_bucket"]
        check(bucket in range(5) and (bucket != 4 or sub in CULTIVATION_SUB_BUCKETS),
              10, row["_location"], "invalid primary_bucket or cultivation sub_bucket")
        check((bucket == 4 and sub == "core_letter") == row["is_core_letter"],
              10, row["_location"], "core_letter tag and is_core_letter must be equivalent")
    return report()
