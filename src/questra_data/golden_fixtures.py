"""Tiny, deterministic A/B handoff package using the locked real tokenizer.

Compilation follows contract §2.4/§3.4/§5.2 with no extra BOS prepended:
`target_ids = token_ids[1:]`, with D20 using the last World token as input
when predicting the first World token after a Self insertion,
explicit per-target `target_loss_domain` (`none` / `world_vdoc` / `self_vself`),
EOS supervised in `world_vdoc` and excluded from `BPB_W`.
"""

import json
import os
import platform
import shutil
import subprocess
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .constants import (
    BASE_MODEL_HF_REVISION, BASE_MODEL_REPO_ID, DOCUMENT_SPLITS, ID_RULE_VERSION,
    SEG_RULE_VERSION,
)
from .ledger import IdentityLedger, LedgerRecord
from .plain_tokenizer import PlainTokenizer, sha256_file, stable_id
from .schemas import (
    CAPABILITY_PROBES_SCHEMA, DEMONSTRATIONS_SCHEMA, DOCUMENTS_SCHEMA, EVAL_CASES_SCHEMA,
    write_parquet_table,
)
from .validator import validate_dataset

PIPELINE_DIR = Path(__file__).resolve().parents[2]
FIXTURES_DIR = PIPELINE_DIR / "fixtures/golden_v1"
DEFAULT_LOCK_PATH = PIPELINE_DIR / "locks/c01_lock.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _id(kind: str, payload: Any) -> str:
    return stable_id("golden_v1:" + kind, "v1.0", payload)


def _window_id(name: str, split: str, index: int) -> str:
    return _id("window", [name, split, index])


def _git_provenance(cwd: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("QUESTRA_GIT_COMMIT", "unknown"), False
    return commit, bool(status)


def compile_cold_start_reference(window_row: dict, demo_row: dict | None) -> dict[str, Any]:
    """Compile validated rows with D20 input selection and explicit loss domains."""
    if demo_row is not None and demo_row["window_id"] != window_row["window_id"]:
        raise ValueError("demonstration window_id differs from document")
    insertions = {item["after_unit_id"]: item for item in demo_row["insertions"]} if demo_row else {}
    token_ids, raw_m_sup, raw_domain = [], [], []
    world_after_exit = {}
    n_world_tokens = 0
    for unit in window_row["units"]:
        ids = unit["token_ids"]
        token_ids.extend(ids)
        raw_m_sup.extend([1] * len(ids))
        raw_domain.extend(["world_vdoc"] * len(ids))
        n_world_tokens += len(ids)
        if unit["unit_id"] in insertions:
            item = insertions[unit["unit_id"]]
            prefix = item["unsupervised_prefix_tokens"]
            self_ids = item["self_token_ids"]
            token_ids.extend([151669, *self_ids, 151670])
            world_after_exit[len(token_ids) - 1] = ids[-1]
            raw_m_sup.extend([0, *([0] * prefix), *([1] * (len(self_ids) - prefix)), 1])
            raw_domain.extend(["none", *(["none"] * prefix), *(["self_vself"] * (len(self_ids) - prefix)), "self_vself"])
    if window_row["is_doc_end"]:
        token_ids.append(151643)
        raw_m_sup.append(1)
        raw_domain.append("world_vdoc")
    input_ids = [world_after_exit.get(i, token) for i, token in enumerate(token_ids[:-1])]
    target_ids = token_ids[1:]
    target_m_sup = raw_m_sup[1:]
    target_loss_domain = raw_domain[1:]
    train_world_target_ids = [
        tid for tid, dom in zip(target_ids, target_loss_domain) if dom == "world_vdoc"
    ]
    bpb_w_target_tokens = sum(
        1 for tid, dom in zip(target_ids, target_loss_domain) if dom == "world_vdoc" and tid != 151643
    )
    return {
        "token_ids": token_ids,
        "input_ids": input_ids,
        "target_ids": target_ids,
        "target_m_sup": target_m_sup,
        "target_loss_domain": target_loss_domain,
        "n_world_tokens": n_world_tokens,
        "bpb_w_target_tokens": bpb_w_target_tokens,
        "bpb_w_utf8_bytes": sum(unit["utf8_bytes"] for unit in window_row["units"]),
        "train_world_target_tokens": len(train_world_target_ids),
        "train_world_target_ids": train_world_target_ids,
        "n_sup_tokens": sum(target_m_sup),
    }


def build_golden_dataset(
    output_dir: Path, tokenizer_plain_path: Path, lock_path: Path | None = None,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    """Materialize dataset_v1 at output_dir; refuse to overwrite nonempty output.

    Fixture budgets and NLLs are synthetic contract examples, not calibration
    results. Provenance records the actual build environment separately from C01.
    """
    output_dir, tokenizer_plain_path = Path(output_dir), Path(tokenizer_plain_path)
    lock_path = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
    spec_path = Path(spec_path) if spec_path is not None else FIXTURES_DIR / "source_spec.json"
    lock, spec = _read_json(lock_path), _read_json(spec_path)
    if (lock["base_model"]["repo_id"], lock["base_model"]["hf_revision"]) != (
        BASE_MODEL_REPO_ID, BASE_MODEL_HF_REVISION,
    ):
        raise ValueError("golden fixtures require the C01 locked Base revision")
    if sha256_file(tokenizer_plain_path) != lock["tokenizer"]["plain_sha256"]:
        raise ValueError("tokenizer_plain.json SHA-256 differs from C01 lock")
    tokenizer = PlainTokenizer(tokenizer_plain_path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"golden output must be empty: {output_dir}")

    def segment(text):
        text = tokenizer.normalize_text(text)
        ids = tokenizer.encode_plain(text)
        return {"text_utf8": text.encode("utf-8"), "token_ids": ids,
                "n_tokens": len(ids), "utf8_bytes": len(text.encode("utf-8"))}

    def units(text, candidate_boundaries=None):
        texts, _ = tokenizer.propose_and_align_units(text, candidate_boundaries)
        return [{"unit_id": i, **segment(text)} for i, text in enumerate(texts)]

    docs, demos, probes, cases = [], [], [], []
    ledger = IdentityLedger()
    for source in spec["documents"]:
        canonical = tokenizer.normalize_text(source["raw_text"])
        digest, n_bytes = tokenizer.canonical_doc_digest(canonical)
        all_units = units(canonical, source.get("candidate_boundaries"))
        counts = source.get("window_unit_counts", [len(all_units)])
        if not counts or any(count < 1 for count in counts) or sum(counts) != len(all_units):
            raise ValueError(f"{source['name']}: window_unit_counts do not cover units")
        document_id, family_id = _id("document", source["name"]), _id("family", source["name"])
        for split in source.get("splits", [source.get("split")]):
            ledger.add_record(LedgerRecord(digest, document_id, "golden_v1/" + source["name"],
                                           "golden_v1", family_id, "fixture source identity", split))
            offset = 0
            for index, count in enumerate(counts):
                window_units = [{**unit, "unit_id": i} for i, unit in
                                enumerate(all_units[offset:offset + count])]
                offset += count
                core = source.get("is_core_letter", False)
                row = {
                    "window_id": _window_id(source["name"], split, index),
                    "document_id": document_id, "family_id": family_id,
                    "doc_canonical_sha256": digest, "doc_canonical_utf8_bytes": n_bytes,
                    "split": split, "window_index": index, "total_windows": len(counts),
                    "is_doc_end": index == len(counts) - 1, "is_core_letter": core,
                    "primary_bucket": source["primary_bucket"],
                    "sub_bucket": source.get("sub_bucket"), "language": source.get("language", "mixed"),
                    "n_units": count, "n_world_tokens": sum(u["n_tokens"] for u in window_units),
                    "utf8_bytes": sum(u["utf8_bytes"] for u in window_units), "units": window_units,
                }
                docs.append(row)
                if split != "train_cold_start":
                    continue
                insertions = []
                for demo in source.get("demonstrations", []):
                    if demo.get("window_index", 0) != index:
                        continue
                    self_part = segment(demo["self_text"])
                    insertions.append({
                        "after_unit_id": demo["after_unit_id"],
                        "self_text_utf8": self_part["text_utf8"], "self_token_ids": self_part["token_ids"],
                        "n_self_tokens": self_part["n_tokens"],
                        "unsupervised_prefix_tokens": demo["unsupervised_prefix_tokens"],
                        "teacher_model": "synthetic-offline-fixture", "finish_reason": "stop",
                        "screening_base_nll_sum": 12.0, "screening_cand_nll_sum": 10.0,
                        "screening_n_tokens": 2,
                    })
                demos.append({"window_id": row["window_id"], "insertions": insertions,
                              "n_insertions": len(insertions),
                              "total_self_tokens": sum(i["n_self_tokens"] for i in insertions)})
    for source in spec["capability_probes"]:
        probes.append({
            "probe_id": _id("probe", source["name"]), "family_id": _id("probe_family", source["name"]),
            "split": source["split"], "probe_type": source["probe_type"], "language": "en",
            "source": "synthetic-offline-fixture", "prefix_units": units(tokenizer.normalize_text(source["raw_prefix"])),
            "reference_continuation": segment(source["reference_continuation"])
                if source.get("reference_continuation") is not None else None,
            "expected_answer": source.get("expected_answer"), "test_code": source.get("test_code"),
            "max_gen_tokens": 32,
        })
    for source in spec["eval_cases"]:
        cases.append({
            "case_id": _id("case", source["name"]), "mother_case_id": _id("case", source["mother_name"]),
            "family_id": _id("case_family", source["mother_name"]), "split": source["split"],
            "variant_type": source["variant_type"], "variant_note": source.get("variant_note"),
            "language": "en", "prefix_units": units(tokenizer.normalize_text(source["raw_prefix"])),
            **{key: segment(source[key]) if source.get(key) is not None else None
               for key in ("good_continuation", "bad_continuation")}, "max_gen_tokens": 32,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tokenizer_plain_path, output_dir / "tokenizer_plain.json")
    for split in DOCUMENT_SPLITS:
        write_parquet_table([row for row in docs if row["split"] == split], DOCUMENTS_SCHEMA,
                            output_dir / f"documents/{split}/part-00000.parquet", ["window_id"])
    for directory, rows, schema, sort_key in (
        ("demonstrations/train_cold_start", demos, DEMONSTRATIONS_SCHEMA, "window_id"),
        ("eval/capability_probes", probes, CAPABILITY_PROBES_SCHEMA, "probe_id"),
        ("eval/eval_cases", cases, EVAL_CASES_SCHEMA, "case_id"),
    ):
        write_parquet_table(rows, schema, output_dir / directory / "part-00000.parquet", [sort_key])
    ledger.save_jsonl(output_dir / "identity_ledger.jsonl")
    selected = sorted((row for row in docs if row["split"] == "train_autonomous"), key=lambda r: r["window_id"])
    actual = sum(row["n_world_tokens"] for row in selected)
    _write_json(output_dir / "calibration_window_ids.json", {
        "source_split": "train_autonomous", "target_world_tokens": actual, "actual_world_tokens": actual,
        "window_ids": [row["window_id"] for row in selected],
        "bucket_token_ratios": {str(bucket): sum(row["n_world_tokens"] for row in selected
                                 if row["primary_bucket"] == bucket) / actual for bucket in range(5)},
    })
    selected = sorted((row for row in docs if row["split"] == "val_dev"), key=lambda r: r["primary_bucket"])
    _write_json(output_dir / "val_probe_ids.json", {
        "source_split": "val_dev", "checkpoint_slice_window_ids": [row["window_id"] for row in selected],
        "checkpoint_slice_n_boundaries": sum(row["n_units"] - 1 for row in selected),
        "human_read_window_ids": [row["window_id"] for row in selected],
    })
    core = [row for row in docs if row["is_core_letter"]]
    git_commit, git_dirty = _git_provenance(PIPELINE_DIR)
    manifest = {
        "contract_version": lock["contract_version"], "dataset_version": spec["fixture_version"],
        "created_at_utc": spec["created_at_utc"], "base_model": lock["base_model"], "tokenizer": lock["tokenizer"],
        "joint_calibration": spec["joint_calibration"], "identity_ledger_file": "identity_ledger.jsonl",
        "provenance": {
            "seg_rule_version": SEG_RULE_VERSION,
            "id_rule_version": ID_RULE_VERSION,
            "python_version": platform.python_version(),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            **{name + "_version": version(name) for name in ("tokenizers", "pyarrow")},
            "fixture_note": spec["description"],
        },
        "splits_summary": {split: {
            "n_windows": sum(row["split"] == split for row in docs),
            "n_world_tokens": sum(row["n_world_tokens"] for row in docs if row["split"] == split),
        } for split in DOCUMENT_SPLITS},
        "core_letter_audit": {
            **{key: core[0][key] for key in ("document_id", "family_id", "doc_canonical_sha256")},
            "exposure_count": 2, "window_ids": [[row["window_id"]] for row in core],
            "splits": [row["split"] for row in core],
        },
        "files_sha256": {path.relative_to(output_dir).as_posix(): sha256_file(path)
                         for path in sorted(output_dir.rglob("*")) if path.is_file()},
    }
    _write_json(output_dir / "dataset_manifest.json", manifest)
    return manifest


def _read_rows(dataset_dir: Path, directory: str) -> list[dict]:
    return [row for path in sorted((dataset_dir / directory).rglob("*.parquet"))
            for row in pq.ParquetFile(path).read().to_pylist()]


def _token_expectations(dataset_dir: Path) -> dict[str, Any]:
    """Content-only snapshot; compilation expectations are stored independently."""
    docs = _read_rows(dataset_dir, "documents")
    documents = {}
    for row in sorted(docs, key=lambda r: (r["split"], r["document_id"], r["window_index"])):
        # The core mother appears twice; keep a single canonical document sequence.
        documents.setdefault((row["document_id"], row["split"]), []).extend(
            tid for unit in row["units"] for tid in unit["token_ids"])
    result = {
        "plain_sha256": sha256_file(dataset_dir / "tokenizer_plain.json"),
        "documents": {doc_id: ids for (doc_id, _), ids in documents.items()},
        "windows": {row["window_id"]: [unit["token_ids"] for unit in row["units"]] for row in docs},
        "demonstrations": {row["window_id"]: [item["self_token_ids"] for item in row["insertions"]]
                           for row in _read_rows(dataset_dir, "demonstrations")},
    }
    for directory, key in (("capability_probes", "probe_id"), ("eval_cases", "case_id")):
        result[directory] = {row[key]: {
            "prefix_units": [unit["token_ids"] for unit in row["prefix_units"]],
            **{name: row[name]["token_ids"] if row[name] is not None else None
               for name in ("reference_continuation", "good_continuation", "bad_continuation") if name in row},
        } for row in _read_rows(dataset_dir, "eval/" + directory)}
    return result


def verify_golden_expectations(
    dataset_dir: Path, fixtures_dir: Path, lock_path: Path | None = None,
) -> None:
    """Reject invalid packages and any deviation from committed ID/mask goldens."""
    dataset_dir, fixtures_dir = Path(dataset_dir), Path(fixtures_dir)
    report = validate_dataset(
        dataset_dir,
        ledger_path=dataset_dir / "identity_ledger.jsonl",
        c01_lock_path=lock_path or DEFAULT_LOCK_PATH,
    )
    if not report.ok:
        raise ValueError(f"golden dataset validation failed: {asdict(report)}")
    if _token_expectations(dataset_dir) != _read_json(fixtures_dir / "expected_token_ids.json"):
        raise ValueError("golden token IDs differ from expected_token_ids.json")
    docs = {row["window_id"]: row for row in _read_rows(dataset_dir, "documents")}
    demos = {row["window_id"]: row for row in _read_rows(dataset_dir, "demonstrations")}
    expected = _read_json(fixtures_dir / "expected_compilation.json")
    actual = {}
    for selection in _read_json(fixtures_dir / "source_spec.json")["compilation_windows"]:
        name, split, index = (selection[key] for key in ("name", "split", "window_index"))
        wid = _window_id(name, split, index)
        actual[f"{name}:{index}"] = {
            "window_id": wid, "compilation": compile_cold_start_reference(docs[wid], demos.get(wid)),
        }
    if (expected["plain_sha256"] != sha256_file(dataset_dir / "tokenizer_plain.json")
            or actual != expected["windows"]):
        raise ValueError("golden compilation differs from expected_compilation.json")
