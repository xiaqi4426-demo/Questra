"""Contract acceptance checks against real Rust BPE and actual Parquet files."""

import copy
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from questra_data.constants import DOCUMENT_SPLITS
from questra_data.ledger import IdentityLedger, LedgerRecord
from questra_data.plain_tokenizer import PlainTokenizer, sha256_bytes, sha256_file
from questra_data.schemas import (
    CAPABILITY_PROBES_SCHEMA, DEMONSTRATIONS_SCHEMA, DOCUMENTS_SCHEMA, EVAL_CASES_SCHEMA,
    IDENTITY_LEDGER_SCHEMA, SINGLE_SEGMENT_STRUCT, UNIT_STRUCT,
    validate_arrow_schema, write_parquet_table,
)
from questra_data.validator import validate_dataset

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = {
    **{f"documents/{split}/part-00000.parquet": DOCUMENTS_SCHEMA for split in DOCUMENT_SPLITS},
    "demonstrations/train_cold_start/part-00000.parquet": DEMONSTRATIONS_SCHEMA,
    "eval/capability_probes/part-00000.parquet": CAPABILITY_PROBES_SCHEMA,
    "eval/eval_cases/part-00000.parquet": EVAL_CASES_SCHEMA,
}
COLD = "documents/train_cold_start/part-00000.parquet"
AUTO = "documents/train_autonomous/part-00000.parquet"
DEV = "documents/val_dev/part-00000.parquet"
CONFIRM = "documents/val_confirm/part-00000.parquet"
DEMOS = "demonstrations/train_cold_start/part-00000.parquet"
PROBES = "eval/capability_probes/part-00000.parquet"
CASES = "eval/eval_cases/part-00000.parquet"


@pytest.fixture(scope="session")
def tokenizer_path(tmp_path_factory):
    real = ROOT / "data_local/artifacts/tokenizers/60017021b1b2309396fc223613422d4a03f9c92ee479535e2e20c71fdd453e3a/tokenizer_plain.json"
    if real.is_file():
        return real
    path = tmp_path_factory.mktemp("plain") / "tokenizer_plain.json"
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}|"
            r" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"
        ), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator([
        "Cold one.\nCold two.\nCold three.\nLetter opening.\nLetter ending.\n",
        "Development 012345.\nAutonomous 012345.\nConfirmation.\n",
        "Good. Bad. Think. if x:\n    pass\n第一段\n  \n第二段 é café",
    ] * 20, trainers.BpeTrainer(vocab_size=800, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer.save(str(path))
    return path


class MiniDataset:
    def __init__(self, directory, tokenizer_path):
        self.directory = directory
        directory.mkdir()
        shutil.copyfile(tokenizer_path, directory / "tokenizer_plain.json")
        self.tokenizer = PlainTokenizer(directory / "tokenizer_plain.json")
        self.rows = {name: [] for name in LAYOUTS}
        self.manifest = copy.deepcopy(json.loads((ROOT / "locks/c01_lock.json").read_text()))
        self.manifest.update({
            "dataset_version": "mini-v1", "created_at_utc": "2026-12-05T00:00:00Z",
            "provenance": {
                "seg_rule_version": "v1.0-pilot", "id_rule_version": "v1.0",
                "git_commit": "0" * 40, "python_version": "3.13.5",
                "tokenizers_version": "0.23.3", "pyarrow_version": "26.0.1",
            },
            "joint_calibration": {
                "world_window_max_tokens": 8192, "world_window_max_tokens_doc_end": 8191,
                "M_max": 64, "S_win_max": 128, "cold_start_delta_W_nats_per_token": 0.0,
                "cold_start_screening_summary": {},
            }, "splits_summary": {},
        })
        self.manifest["tokenizer"]["plain_sha256"] = sha256_file(directory / "tokenizer_plain.json")
        self.document("cold", "train_cold_start", [["Cold one.\n", "Cold two.\n"], ["Cold three.\n"]])
        for split, prefix in (("train_autonomous", "Autonomous"), ("val_dev", "Development")):
            for bucket in range(5):
                self.document(f"{prefix}-{bucket}", split, [[f"{prefix} {bucket}.\n"]], bucket=bucket)
        self.document("confirm", "val_confirm", [["Confirmation.\n"]])
        for exposure, split in enumerate(("train_cold_start", "train_autonomous")):
            self.document("letter", split, [["Letter opening.\n"], ["Letter ending.\n"]],
                          core=True, exposure=exposure, bucket=4)
        core = [row for rows in self.rows.values() for row in rows if row.get("is_core_letter")]
        self.manifest["core_letter_audit"] = {
            **{key: core[0][key] for key in ("document_id", "family_id", "doc_canonical_sha256")},
            "exposure_count": 2,
            "window_ids": [[row["window_id"] for row in core if row["split"] == split]
                           for split in ("train_cold_start", "train_autonomous")],
            "splits": ["train_cold_start", "train_autonomous"],
        }
        for row in self.rows[COLD]:
            insertions = []
            if row["n_units"] > 1:
                text = "Think."
                ids = self.tokenizer.encode_plain(text)
                insertions = [{"after_unit_id": 0, "self_text_utf8": text.encode(), "self_token_ids": ids,
                               "n_self_tokens": len(ids), "unsupervised_prefix_tokens": 0,
                               "teacher_model": "offline-test", "finish_reason": "stop",
                               "screening_base_nll_sum": 12.0, "screening_cand_nll_sum": 10.0,
                               "screening_n_tokens": 2}]
            self.rows[DEMOS].append({"window_id": row["window_id"], "insertions": insertions,
                                     "n_insertions": len(insertions),
                                     "total_self_tokens": sum(i["n_self_tokens"] for i in insertions)})
        for split in ("val_dev", "val_confirm"):
            self.rows[PROBES].append({
                "probe_id": "probe-" + split, "family_id": "probe-family-" + split,
                "split": split, "probe_type": "logic_derivation", "language": "en", "source": None,
                "prefix_units": [self.unit("Probe prefix.\n")], "reference_continuation": self.segment("Answer."),
                "expected_answer": None, "test_code": None, "max_gen_tokens": 16,
            })
        root = {"case_id": "A", "mother_case_id": "A", "family_id": "case-family-dev", "split": "val_dev",
                "variant_type": "anything", "variant_note": None, "language": "en",
                "prefix_units": [self.unit("Case prefix.\n")], "good_continuation": self.segment("Good."),
                "bad_continuation": self.segment("Bad."), "max_gen_tokens": None}
        self.rows[CASES] = [root, {**copy.deepcopy(root), "case_id": "B"},
                            {**copy.deepcopy(root), "case_id": "C", "mother_case_id": "C",
                             "family_id": "case-family-confirm", "split": "val_confirm",
                             "good_continuation": None, "bad_continuation": None, "max_gen_tokens": 16}]
        selected = self.rows[AUTO]
        actual = sum(row["n_world_tokens"] for row in selected)
        self.calibration = {"source_split": "train_autonomous", "target_world_tokens": actual,
                            "actual_world_tokens": actual, "window_ids": [r["window_id"] for r in selected],
                            "bucket_token_ratios": {str(bucket): sum(r["n_world_tokens"] for r in selected
                                if r["primary_bucket"] == bucket) / actual for bucket in range(5)}}
        self.val_index = {"source_split": "val_dev", "checkpoint_slice_window_ids": [self.rows[DEV][0]["window_id"]],
                          "checkpoint_slice_n_boundaries": 0,
                          "human_read_window_ids": [row["window_id"] for row in self.rows[DEV]]}
        self.write_ledger = True
        self.write()

    def segment(self, text):
        ids = self.tokenizer.encode_plain(text)
        return {"text_utf8": text.encode(), "token_ids": ids, "n_tokens": len(ids), "utf8_bytes": len(text.encode())}

    def unit(self, text, index=0):
        return {"unit_id": index, **self.segment(text)}

    def document(self, doc_id, split, windows, bucket=0, core=False, exposure=0):
        text = "".join(unit for window in windows for unit in window)
        self.tokenizer.verify_units_equivalence(text, [unit for window in windows for unit in window])
        for index, texts in enumerate(windows):
            units = [self.unit(text, i) for i, text in enumerate(texts)]
            self.rows[f"documents/{split}/part-00000.parquet"].append({
                "window_id": f"{doc_id}-e{exposure}-w{index}", "document_id": doc_id, "family_id": "family-" + doc_id,
                "doc_canonical_sha256": sha256_bytes(text.encode()), "doc_canonical_utf8_bytes": len(text.encode()),
                "split": split, "window_index": index, "total_windows": len(windows),
                "is_doc_end": index == len(windows) - 1, "is_core_letter": core, "primary_bucket": bucket,
                "sub_bucket": "core_letter" if core else "5a_story" if bucket == 4 else None,
                "language": "en", "n_units": len(units), "n_world_tokens": sum(u["n_tokens"] for u in units),
                "utf8_bytes": sum(u["utf8_bytes"] for u in units), "units": units,
            })

    def write(self):
        for path, rows in self.rows.items():
            write_parquet_table(rows, LAYOUTS[path], self.directory / path)
        for name, data in (("calibration_window_ids.json", self.calibration), ("val_probe_ids.json", self.val_index)):
            (self.directory / name).write_text(json.dumps(data), encoding="utf-8")
        if self.write_ledger:
            ledger_file = self.directory / "identity_ledger.jsonl"
            IdentityLedger(ledger_records(self)).save_jsonl(ledger_file)
            self.manifest["identity_ledger_file"] = "identity_ledger.jsonl"
        self.refresh_hashes()

    def refresh_hashes(self):
        self.manifest["files_sha256"] = {path.relative_to(self.directory).as_posix(): sha256_file(path)
                                          for path in self.directory.rglob("*")
                                          if path.is_file() and path.name != "dataset_manifest.json"}
        self.write_manifest()

    def write_manifest(self):
        (self.directory / "dataset_manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def validate(self, **kwargs):
        return validate_dataset(self.directory, **kwargs)


@pytest.fixture
def mini(tmp_path, tokenizer_path):
    return MiniDataset(tmp_path / "dataset_v1", tokenizer_path)


def assert_rule(mini, rule, **kwargs):
    report = mini.validate(**kwargs)
    assert not report.ok
    assert str(rule) in {issue.rule for issue in report.issues}, report.issues
    assert all(issue.location and issue.message for issue in report.issues)


def test_valid_dataset_and_order_independent_exposures(mini):
    report = mini.validate()
    assert report.ok, report.issues
    assert report.stats == {"documents": 17, "demonstrations": 4, "capability_probes": 2, "eval_cases": 3}
    for rows in mini.rows.values():
        rows.reverse()
    mini.write()
    assert mini.validate().ok


@pytest.mark.parametrize("fault", [
    "contract", "repo", "revision", "status", "missing_key", "bad_file_metadata", "bad_verified_flag",
    "snapshot_incomplete", "snapshot_prefix", "tokenizer_hash", "file_hash",
    "unlisted_shard", "missing_shard", "missing_calibration_hash", "missing_val_hash", "missing_tokenizer_hash",
    "tokenizer_constants", "escaped_path", "malformed_manifest",
])
def test_rule1_manifest_and_hashes(mini, fault):
    m = mini.manifest
    if fault in {"repo", "revision", "status"}:
        m["base_model"][{"repo": "repo_id", "revision": "hf_revision", "status": "snapshot_status"}[fault]] = "wrong"
    elif fault == "contract": m["contract_version"] = "2.0"
    elif fault == "missing_key": del m["joint_calibration"]["M_max"]
    elif fault == "bad_file_metadata": m["base_model"]["files"]["config.json"] = {}
    elif fault == "bad_verified_flag": m["base_model"]["files"]["config.json"]["verified"] = "yes"
    elif fault in {"snapshot_incomplete", "snapshot_prefix"}:
        m["base_model"]["snapshot_status"] = "snapshot_verified"
        if fault == "snapshot_prefix":
            for meta in m["base_model"]["files"].values():
                meta["verified"] = True
        else: m["base_model"]["r2_snapshot_prefix"] = "artifacts/base/original/"
    elif fault == "tokenizer_hash": m["tokenizer"]["plain_sha256"] = "a" * 64
    elif fault == "file_hash": m["files_sha256"][COLD] = "a" * 64
    elif fault == "unlisted_shard": shutil.copyfile(mini.directory / COLD, mini.directory / COLD.replace("00000", "00001"))
    elif fault == "missing_shard": (mini.directory / COLD).unlink()
    elif fault.startswith("missing_"):
        del m["files_sha256"][{"missing_calibration_hash": "calibration_window_ids.json", "missing_val_hash": "val_probe_ids.json",
                                 "missing_tokenizer_hash": "tokenizer_plain.json"}[fault]]
    elif fault == "tokenizer_constants": m["tokenizer"]["control_token_ids"]["to_self"] = 1
    elif fault == "escaped_path": m["files_sha256"]["../escape"] = "a" * 64
    elif fault == "malformed_manifest":
        (mini.directory / "dataset_manifest.json").write_text("{")
        assert_rule(mini, 1)
        return
    mini.write_manifest()
    assert_rule(mini, 1)


@pytest.mark.parametrize("table,kind", [(COLD, "world"), (DEMOS, "self"), (PROBES, "prefix"), (CASES, "continuation")])
@pytest.mark.parametrize("fault", ["negative_id", "control_id", "wrong_ids", "n_tokens", "bad_utf8", "crlf", "nfd"])
def test_rule2_content_in_every_table(mini, table, kind, fault):
    row = mini.rows[table][0]
    item = {"world": lambda: row["units"][0], "self": lambda: row["insertions"][0],
            "prefix": lambda: row["prefix_units"][0], "continuation": lambda: row["good_continuation"]}[kind]()
    ids_key, count_key, text_key = (("self_token_ids", "n_self_tokens", "self_text_utf8") if kind == "self"
                                     else ("token_ids", "n_tokens", "text_utf8"))
    if fault in {"negative_id", "control_id", "wrong_ids"}:
        item[ids_key][0] = {"negative_id": -1, "control_id": 151643, "wrong_ids": 151642}[fault]
    elif fault == "n_tokens": item[count_key] += 1
    else: item[text_key] = {"bad_utf8": b"\xff", "crlf": b"x\r\ny", "nfd": "e\u0301".encode()}[fault]
    mini.write()
    assert_rule(mini, 2)


@pytest.mark.parametrize("fault", ["type", "name", "nullable", "nested_type", "nested_nullable", "null_value", "byte_count"])
def test_rule2_schema_and_counts(mini, fault):
    if fault == "byte_count":
        mini.rows[PROBES][0]["reference_continuation"]["utf8_bytes"] += 1
        mini.write()
    elif fault == "null_value":
        row = mini.rows[COLD][0]
        row["family_id"] = None
        # Construct directly to exercise untrusted nullable values.
        schema = DOCUMENTS_SCHEMA.set(2, pa.field("family_id", pa.string()))
        pq.write_table(pa.Table.from_pylist(mini.rows[COLD], schema=schema), mini.directory / COLD)
        mini.refresh_hashes()
    else:
        schema = DOCUMENTS_SCHEMA
        if fault == "type": schema = schema.set(4, pa.field("doc_canonical_utf8_bytes", pa.int32(), False))
        elif fault == "name": schema = schema.set(0, pa.field("other_id", pa.string(), False))
        elif fault == "nullable": schema = schema.set(0, pa.field("window_id", pa.string()))
        else:
            fields = list(UNIT_STRUCT)
            fields[0] = pa.field("unit_id", pa.int64() if fault == "nested_type" else pa.int32(), fault == "nested_nullable")
            schema = schema.set(schema.get_field_index("units"), pa.field("units", pa.list_(pa.struct(fields)), False))
        rows = copy.deepcopy(mini.rows[COLD])
        if fault == "name":
            for row in rows: row["other_id"] = row.pop("window_id")
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), mini.directory / COLD)
        mini.refresh_hashes()
    assert_rule(mini, 2)


@pytest.mark.parametrize("fault", ["unit_order", "dropped_paragraph", "wrong_sha", "wrong_doc_bytes", "gap", "duplicate_index", "non_equivalent_window", "non_equivalent_document", "probe_cut", "case_cut"])
def test_rule3_reconstruction_and_equivalence(mini, fault):
    row = mini.rows[COLD][0]
    if fault == "unit_order": row["units"][0]["unit_id"] = 1
    elif fault == "dropped_paragraph":
        row["units"].pop()
        row.update(n_units=1, n_world_tokens=row["units"][0]["n_tokens"], utf8_bytes=row["units"][0]["utf8_bytes"])
    elif fault == "wrong_sha": row["doc_canonical_sha256"] = "a" * 64
    elif fault == "wrong_doc_bytes": row["doc_canonical_utf8_bytes"] += 1
    elif fault == "gap": mini.rows[COLD][1]["window_index"] = 2
    elif fault == "duplicate_index": mini.rows[COLD][1]["window_index"] = 0
    else:
        texts = ["if x:\n    ", "pass"]
        with pytest.raises(ValueError): mini.tokenizer.verify_units_equivalence("".join(texts), texts)
        if fault == "non_equivalent_document":
            for target, text in zip(mini.rows[COLD][:2], texts):
                target["units"] = [mini.unit(text)]
        else:
            target = mini.rows[PROBES][0] if fault == "probe_cut" else mini.rows[CASES][0] if fault == "case_cut" else row
            target["units" if target is row else "prefix_units"] = [mini.unit(text, i) for i, text in enumerate(texts)]
    mini.write()
    assert_rule(mini, 3)


@pytest.mark.parametrize("fault", ["n_units", "tokens", "bytes", "end_flag", "end_8192", "middle_8193", "zero_length", "physical_split", "duplicate_window"])
def test_rule4_window_limits_and_counts(mini, fault):
    row = mini.rows[COLD][0]
    if fault in {"n_units", "tokens", "bytes"}: row[{"n_units": "n_units", "tokens": "n_world_tokens", "bytes": "utf8_bytes"}[fault]] += 1
    elif fault == "end_flag": row["is_doc_end"] = True
    elif fault in {"end_8192", "middle_8193", "zero_length"}:
        target = mini.rows[COLD][1] if fault == "end_8192" else row
        # Qwen-style numeric pretokenization produces one token per digit.
        size = 8192 if fault == "end_8192" else 8193 if fault == "middle_8193" else 0
        unit = mini.unit("1" * size)
        assert unit["n_tokens"] == size
        target.update(units=[unit], n_units=1, n_world_tokens=size, utf8_bytes=unit["utf8_bytes"])
    elif fault == "physical_split": row["split"] = "train_autonomous"
    else: mini.rows[DEV][0]["window_id"] = row["window_id"]
    mini.write()
    assert_rule(mini, 4)


@pytest.mark.parametrize("fault", ["family_train_dev", "family_dev_confirm", "hash_other_family", "probe_family", "case_family", "ledger_conflict", "ledger_mismatch", "ledger_missing_file", "ledger_omitted"])
def test_rule5_identity_isolation(mini, fault):
    if fault == "family_train_dev": mini.rows[DEV][0]["family_id"] = mini.rows[COLD][0]["family_id"]
    elif fault == "family_dev_confirm": mini.rows[CONFIRM][0]["family_id"] = mini.rows[DEV][0]["family_id"]
    elif fault == "hash_other_family": mini.rows[DEV][0]["doc_canonical_sha256"] = mini.rows[COLD][0]["doc_canonical_sha256"]
    elif fault == "probe_family": mini.rows[PROBES][0]["family_id"] = mini.rows[COLD][0]["family_id"]
    elif fault == "case_family": mini.rows[CASES][-1]["family_id"] = mini.rows[CASES][0]["family_id"]
    elif fault == "ledger_omitted":
        mini.write_ledger = False
        (mini.directory / "identity_ledger.jsonl").unlink(missing_ok=True)
        mini.manifest.pop("identity_ledger_file", None)
    else:
        mini.write_ledger = False
        records = ledger_records(mini)
        if fault == "ledger_conflict": records.append(replace(records[0], split="val_confirm"))
        if fault == "ledger_mismatch": records.pop(0)
        if fault == "ledger_missing_file":
            (mini.directory / "identity_ledger.jsonl").unlink(missing_ok=True)
        else:
            IdentityLedger(records).save_jsonl(mini.directory / "identity_ledger.jsonl")
        mini.manifest["identity_ledger_file"] = "identity_ledger.jsonl"
    mini.write()
    assert_rule(mini, 5)


@pytest.mark.parametrize("fault", ["ordinary_duplicate", "ordinary_spans_train", "one_exposure", "three_exposures", "core_in_val", "audit_count", "audit_id", "audit_hash", "audit_windows", "audit_splits", "audit_association", "audit_malformed", "incomplete_exposure", "core_duplicate_id"])
def test_rule6_exposure_audit(mini, fault):
    if fault == "ordinary_duplicate":
        duplicate = copy.deepcopy(mini.rows[COLD][0]); duplicate["window_id"] = "ordinary-copy"
        mini.rows[COLD].append(duplicate)
    elif fault == "ordinary_spans_train":
        row = mini.rows[COLD].pop(1); row["split"] = "train_autonomous"; mini.rows[AUTO].append(row)
    elif fault == "one_exposure": mini.rows[AUTO] = [r for r in mini.rows[AUTO] if not r["is_core_letter"]]
    elif fault == "three_exposures":
        rows = copy.deepcopy([r for r in mini.rows[AUTO] if r["is_core_letter"]])
        for row in rows: row["window_id"] += "-copy"
        mini.rows[AUTO].extend(rows)
    elif fault == "core_in_val":
        rows = [r for r in mini.rows[AUTO] if r["is_core_letter"]]
        mini.rows[AUTO] = [r for r in mini.rows[AUTO] if not r["is_core_letter"]]
        for row in rows: row["split"] = "val_dev"
        mini.rows[DEV].extend(rows)
    elif fault == "audit_association": mini.manifest["core_letter_audit"]["splits"].reverse()
    elif fault == "audit_malformed": mini.manifest["core_letter_audit"]["window_ids"] = [None]
    elif fault.startswith("audit_"):
        key = {"audit_count": "exposure_count", "audit_id": "document_id", "audit_hash": "doc_canonical_sha256",
               "audit_windows": "window_ids", "audit_splits": "splits"}[fault]
        mini.manifest["core_letter_audit"][key] = 1 if key == "exposure_count" else [] if key in {"window_ids", "splits"} else "wrong"
    elif fault == "incomplete_exposure": mini.rows[AUTO].pop()
    elif fault == "core_duplicate_id": mini.rows[AUTO][-1]["window_id"] = mini.rows[COLD][-1]["window_id"]
    mini.write()
    assert_rule(mini, 6)


@pytest.mark.parametrize("fault", ["cal_source", "cal_duplicate", "cal_unknown", "cal_actual", "cal_target", "cal_ratio", "val_source", "val_duplicate", "val_unknown", "human_duplicate", "boundaries", "bucket_coverage"])
def test_rule7_index_lists(mini, fault):
    cal, val = mini.calibration, mini.val_index
    if fault == "cal_source": cal["source_split"] = "val_dev"
    elif fault == "cal_duplicate": cal["window_ids"].append(cal["window_ids"][0])
    elif fault == "cal_unknown": cal["window_ids"].append(mini.rows[DEV][0]["window_id"])
    elif fault == "cal_actual": cal["actual_world_tokens"] += 1
    elif fault == "cal_target": cal["target_world_tokens"] = 1000000
    elif fault == "cal_ratio": cal["bucket_token_ratios"]["0"] += 0.1
    elif fault == "val_source": val["source_split"] = "val_confirm"
    elif fault == "val_duplicate": val["checkpoint_slice_window_ids"] *= 2
    elif fault == "val_unknown": val["human_read_window_ids"].append("missing")
    elif fault == "human_duplicate": val["human_read_window_ids"] *= 2
    elif fault == "boundaries": val["checkpoint_slice_n_boundaries"] += 1
    elif fault == "bucket_coverage": val["human_read_window_ids"].pop()
    mini.write()
    assert_rule(mini, 7)


@pytest.mark.parametrize("fault", ["duplicate_container", "missing_container", "extra_container", "count", "total", "S_win_max", "M_max", "cut_negative", "cut_final", "cut_order", "prefix_negative", "prefix_all", "length_finish", "screening_count", "screening_nan", "screening_inf"])
def test_rule8_demonstrations(mini, fault):
    row = mini.rows[DEMOS][0]; item = row["insertions"][0]
    if fault == "duplicate_container": mini.rows[DEMOS].append(copy.deepcopy(row))
    elif fault == "missing_container": mini.rows[DEMOS].pop()
    elif fault == "extra_container": mini.rows[DEMOS].append({**copy.deepcopy(row), "window_id": "missing"})
    elif fault == "count": row["n_insertions"] += 1
    elif fault == "total": row["total_self_tokens"] += 1
    elif fault == "S_win_max": mini.manifest["joint_calibration"]["S_win_max"] = 0
    elif fault == "M_max": mini.manifest["joint_calibration"]["M_max"] = 1; item["n_self_tokens"] = 2
    elif fault == "cut_negative": item["after_unit_id"] = -1
    elif fault == "cut_final": item["after_unit_id"] = 1
    elif fault == "cut_order": row["insertions"].append(copy.deepcopy(item))
    elif fault == "prefix_negative": item["unsupervised_prefix_tokens"] = -1
    elif fault == "prefix_all": item["unsupervised_prefix_tokens"] = item["n_self_tokens"]
    elif fault == "length_finish": item["finish_reason"] = "length"
    elif fault == "screening_count": item["screening_n_tokens"] = 0
    elif fault == "screening_nan": item["screening_base_nll_sum"] = float("nan")
    elif fault == "screening_inf": item["screening_cand_nll_sum"] = float("inf")
    mini.write()
    assert_rule(mini, 8)


@pytest.mark.parametrize("fault", ["duplicate_probe", "duplicate_case", "probe_split", "case_split", "probe_type", "probe_limit", "case_limit", "missing_free_limit", "unpaired", "identical_pair", "missing_root", "cycle", "multi_hop", "mother_split", "mother_family"])
def test_rule9_eval_containers(mini, fault):
    a, b, c = mini.rows[CASES]
    if fault == "duplicate_probe": mini.rows[PROBES].append(copy.deepcopy(mini.rows[PROBES][0]))
    elif fault == "duplicate_case": mini.rows[CASES].append(copy.deepcopy(a))
    elif fault == "probe_split": mini.rows[PROBES][0]["split"] = "train_autonomous"
    elif fault == "case_split": a["split"] = "train_cold_start"
    elif fault == "probe_type": mini.rows[PROBES][0]["probe_type"] = "unknown"
    elif fault == "probe_limit": mini.rows[PROBES][0]["max_gen_tokens"] = 0
    elif fault == "case_limit": a["max_gen_tokens"] = 0
    elif fault == "missing_free_limit": c["max_gen_tokens"] = None
    elif fault == "unpaired": a["bad_continuation"] = None
    elif fault == "identical_pair": a["bad_continuation"] = copy.deepcopy(a["good_continuation"])
    elif fault == "missing_root": b["mother_case_id"] = "missing"
    elif fault == "cycle": a["mother_case_id"] = "B"; b["mother_case_id"] = "A"
    elif fault == "multi_hop": c.update(mother_case_id="B", family_id=a["family_id"], split="val_dev")
    elif fault == "mother_split": b["split"] = "val_confirm"
    elif fault == "mother_family": b["family_id"] = "other"
    mini.write()
    assert_rule(mini, 9)


@pytest.mark.parametrize("fault", ["primary", "missing_sub", "bad_sub", "core_flag", "core_tag"])
def test_rule10_bucket_labels(mini, fault):
    if fault == "primary": mini.rows[DEV][0]["primary_bucket"] = 5
    elif fault in {"missing_sub", "bad_sub"}: mini.rows[DEV][-1]["sub_bucket"] = None if fault == "missing_sub" else "bad"
    elif fault == "core_flag": mini.rows[COLD][-1]["is_core_letter"] = False
    elif fault == "core_tag": mini.rows[DEV][-1]["sub_bucket"] = "core_letter"
    mini.write()
    assert_rule(mini, 10)


def ledger_records(mini):
    identities = {(r["document_id"], r["family_id"], r["doc_canonical_sha256"], r["split"])
                  for path, rows in mini.rows.items() if path.startswith("documents/") for r in rows}
    return [LedgerRecord(digest, doc, "offline", None, family, None, split)
            for doc, family, digest, split in sorted(identities)]


@pytest.mark.parametrize("suffix", ["jsonl", "parquet"])
def test_ledger_roundtrip_and_dataset_membership(mini, suffix):
    (mini.directory / "identity_ledger.jsonl").unlink(missing_ok=True)
    ledger = IdentityLedger()
    records = ledger_records(mini)
    for record in records: ledger.add_record(record)
    path = mini.directory / f"identity_ledger.{suffix}"
    getattr(ledger, "save_" + suffix)(path)
    loaded = IdentityLedger.load(path)
    assert {tuple(asdict(r).values()) for r in loaded.records} == {tuple(asdict(r).values()) for r in records}
    assert loaded.find_conflicts() == []
    mini.manifest["identity_ledger_file"] = path.name
    mini.refresh_hashes()
    assert mini.validate().ok
    assert mini.validate(ledger_path=path).ok


@pytest.mark.parametrize("identity", ["family_id", "doc_canonical_sha256"])
def test_ledger_rejects_conflicting_add_without_mutation(identity):
    first = LedgerRecord("a" * 64, "doc", "source", None, "family", None, "train_cold_start")
    ledger = IdentityLedger([first])
    ledger.add_record(replace(first, split="train_autonomous"))
    candidate = replace(first, document_id="doc-val", doc_canonical_sha256="b" * 64, family_id="other", split="val_dev")
    candidate = replace(candidate, **{identity: getattr(first, identity)})
    with pytest.raises(ValueError, match=identity): ledger.add_record(candidate)
    assert len(ledger.records) == 2
    assert len(IdentityLedger([first, candidate]).find_conflicts()) == 1


def test_writer_schema_and_deterministic_sort(tmp_path):
    path = tmp_path / "ledger.parquet"
    rows = [asdict(LedgerRecord("b", "two", "source", None, "b", None, "val_dev")),
            asdict(LedgerRecord("a", "one", "source", None, "a", None, "train_autonomous"))]
    write_parquet_table(rows, IDENTITY_LEDGER_SCHEMA, path, ["document_id"])
    first = path.read_bytes()
    write_parquet_table(rows[::-1], IDENTITY_LEDGER_SCHEMA, path, ["document_id"])
    assert path.read_bytes() == first
    table = pq.ParquetFile(path).read()
    assert table.column("document_id").to_pylist() == ["one", "two"]
    assert validate_arrow_schema(table.schema, IDENTITY_LEDGER_SCHEMA, "ledger") == []
    assert all(not field.nullable for field in UNIT_STRUCT)
    assert list(SINGLE_SEGMENT_STRUCT) == list(UNIT_STRUCT)[1:]
    rows[0]["document_id"] = None
    with pytest.raises(ValueError, match="required value is null"):
        write_parquet_table(rows, IDENTITY_LEDGER_SCHEMA, path)


def test_verified_snapshot_and_opus_review_regressions(mini, tmp_path):
    c01_lock = ROOT / "locks/c01_lock.json"
    # 1. Self-upgrading snapshot_status in manifest while C01 lock is still metadata_locked MUST fail Rule 1.
    base = mini.manifest["base_model"]
    base["snapshot_status"] = "snapshot_verified"
    for meta in base["files"].values():
        meta["verified"] = True
    base["r2_snapshot_prefix"] = f"artifacts/base/{base['hf_revision']}/original/"
    mini.write_manifest()
    assert_rule(mini, 1, c01_lock_path=c01_lock)

    # Matching a genuinely promoted snapshot_verified lock passes Rule 1.
    verified_lock = copy.deepcopy(json.loads(c01_lock.read_text(encoding="utf-8")))
    verified_lock["base_model"] = copy.deepcopy(base)
    verified_lock_path = tmp_path / "c01_lock_verified.json"
    verified_lock_path.write_text(json.dumps(verified_lock), encoding="utf-8")
    report = mini.validate(c01_lock_path=verified_lock_path)
    assert report.ok, report.issues

    # Extra unlisted files entry (e.g. evil.safetensors) fails C01 lock check.
    base["files"]["evil.safetensors"] = {
        "size_bytes": 16, "sha256": "b" * 64, "verified": True,
    }
    mini.write_manifest()
    assert_rule(mini, 1, c01_lock_path=verified_lock_path)
    del base["files"]["evil.safetensors"]

    # 2. P0-1: Swapping tokenizer bytes with self-consistent manifest fails C01 lock check.
    tok_path = mini.directory / "tokenizer_plain.json"
    tok_data = json.loads(tok_path.read_text(encoding="utf-8"))
    tok_path.write_text(json.dumps(tok_data, indent=2), encoding="utf-8")
    mini.manifest["tokenizer"]["plain_sha256"] = sha256_file(tok_path)
    mini.refresh_hashes()
    assert_rule(mini, 1, c01_lock_path=verified_lock_path)


def test_eval_family_collision_against_ledger_and_tolerance_cap(mini):
    # Cross-version eval family_id collision against a TRAIN record in ledger must fail Rule 5.
    records = ledger_records(mini)
    records.append(LedgerRecord(
        "d" * 64, "historical-train-doc", "hist", None,
        mini.rows[CASES][0]["family_id"], None, "train_autonomous",
    ))
    mini.write_ledger = False
    ledger_file = mini.directory / "identity_ledger.jsonl"
    IdentityLedger(records).save_jsonl(ledger_file)
    mini.refresh_hashes()
    assert_rule(mini, 5)

    # Absurdly wide self-declared tolerances in calibration_window_ids.json must fail Rule 7.
    mini.write_ledger = True
    mini.calibration["target_world_tokens_tolerance"] = 10**9
    mini.calibration["bucket_ratio_tolerance"] = 1.0
    mini.write()
    assert_rule(mini, 7)


@pytest.mark.parametrize("table,prefix,cont", [
    ("case", "第一段\n", "  \n第二段"),
    ("case", "她说：“可以。", "”然后离开。"),
    ("probe", "第一段\n", "  \n第二段"),
    ("probe", "Cafe", "\u0301."),
])
def test_p1_3_eval_seam_tokenization_and_nfc_equivalence(mini, table, prefix, cont):
    if table == "case":
        mini.rows[CASES][0]["prefix_units"] = [mini.unit(prefix)]
        mini.rows[CASES][0]["good_continuation"] = mini.segment(cont)
    else:
        mini.rows[PROBES][0]["prefix_units"] = [mini.unit(prefix)]
        mini.rows[PROBES][0]["reference_continuation"] = mini.segment(cont)
    mini.write()
    assert_rule(mini, 9)


def test_p0_2_intra_train_duplicate_content_and_third_letter_rejected(mini):
    # Sneaking the core letter as a 3rd ordinary doc in train_autonomous must fail Rule 6.
    letter_rows = copy.deepcopy([r for r in mini.rows[AUTO] if r["is_core_letter"]])
    for i, row in enumerate(letter_rows):
        row["window_id"] = f"sneaky-letter-w{i}"
        row["document_id"] = "sneaky-doc"
        row["family_id"] = "sneaky-family"
        row["is_core_letter"] = False
        row["primary_bucket"] = 3
        row["sub_bucket"] = None
    mini.rows[AUTO].extend(letter_rows)
    mini.write()
    assert_rule(mini, 6)

    # Ledger also rejects same doc_canonical_sha256 under distinct document_id in TRAIN.
    first = LedgerRecord("c" * 64, "doc1", "src", None, "fam1", None, "train_autonomous")
    dup = LedgerRecord("c" * 64, "doc2", "src", None, "fam2", None, "train_autonomous")
    ledger = IdentityLedger([first])
    with pytest.raises(ValueError, match="doc_canonical_sha256"):
        ledger.add_record(dup)
    assert IdentityLedger([first, dup]).find_conflicts()


def test_p1_1_calibration_bucket_alignment_and_window_tolerance(mini):
    # 100% bucket-0 calibration with truthful self-reported ratios fails alignment vs train_autonomous.
    b0 = [r for r in mini.rows[AUTO] if r["primary_bucket"] == 0]
    actual = sum(r["n_world_tokens"] for r in b0)
    mini.calibration = {
        "source_split": "train_autonomous", "target_world_tokens": actual,
        "actual_world_tokens": actual, "window_ids": [r["window_id"] for r in b0],
        "bucket_token_ratios": {"0": 1.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0},
    }
    mini.write()
    assert_rule(mini, 7)


def test_p1_2_same_split_hash_named_core_exposures_nested_audit(mini):
    # Put both multi-window core exposures in train_autonomous with hash-like IDs whose
    # lexicographical order swaps w0/w1 between exposures: nested audit must still pass!
    cold_core = [r for r in mini.rows[COLD] if r["is_core_letter"]]
    mini.rows[COLD] = [r for r in mini.rows[COLD] if not r["is_core_letter"]]
    mini.rows[DEMOS] = [r for r in mini.rows[DEMOS] if r["window_id"] not in {c["window_id"] for c in cold_core}]
    auto_core = [r for r in mini.rows[AUTO] if r["is_core_letter"]]
    # Exposure 0: w0="zzz-a0", w1="aaa-a1"; Exposure 1: w0="aaa-b0", w1="zzz-b1"
    exp0_ids = ["zzz-a0", "aaa-a1"]
    exp1_ids = ["aaa-b0", "zzz-b1"]
    for row, wid in zip(sorted(cold_core, key=lambda r: r["window_index"]), exp0_ids):
        row["split"] = "train_autonomous"
        row["window_id"] = wid
        mini.rows[AUTO].append(row)
    for row, wid in zip(sorted(auto_core, key=lambda r: r["window_index"]), exp1_ids):
        row["window_id"] = wid
    mini.manifest["core_letter_audit"]["window_ids"] = [exp0_ids, exp1_ids]
    mini.manifest["core_letter_audit"]["splits"] = ["train_autonomous", "train_autonomous"]
    selected = mini.rows[AUTO]
    actual = sum(r["n_world_tokens"] for r in selected)
    mini.calibration = {
        "source_split": "train_autonomous", "target_world_tokens": actual,
        "actual_world_tokens": actual, "window_ids": [r["window_id"] for r in selected],
        "bucket_token_ratios": {str(b): sum(r["n_world_tokens"] for r in selected
            if r["primary_bucket"] == b) / actual for b in range(5)},
    }
    mini.write()
    report = mini.validate()
    assert report.ok, report.issues

    # Flat core_letter_audit.window_ids must now be rejected.
    mini.manifest["core_letter_audit"]["window_ids"] = exp0_ids + exp1_ids
    mini.write_manifest()
    assert_rule(mini, 6)
