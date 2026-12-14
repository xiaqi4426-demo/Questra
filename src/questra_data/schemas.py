"""Exact Arrow layouts for data contract v1.0 and deterministic Parquet IO."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq


def _field(name: str, dtype: pa.DataType, nullable: bool = False) -> pa.Field:
    return pa.field(name, dtype, nullable=nullable)


UNIT_STRUCT = pa.struct([
    _field("unit_id", pa.int32()),
    _field("text_utf8", pa.binary()),
    _field("token_ids", pa.list_(pa.int32())),
    _field("n_tokens", pa.int32()),
    _field("utf8_bytes", pa.int32()),
])
SINGLE_SEGMENT_STRUCT = pa.struct(list(UNIT_STRUCT)[1:])
DOCUMENTS_SCHEMA = pa.schema([
    *[_field(name, pa.string()) for name in (
        "window_id", "document_id", "family_id", "doc_canonical_sha256",
    )],
    _field("doc_canonical_utf8_bytes", pa.int64()),
    _field("split", pa.string()),
    _field("window_index", pa.int32()),
    _field("total_windows", pa.int32()),
    _field("is_doc_end", pa.bool_()),
    _field("is_core_letter", pa.bool_()),
    _field("primary_bucket", pa.uint8()),
    _field("sub_bucket", pa.string(), True),
    _field("language", pa.string()),
    _field("n_units", pa.int32()),
    _field("n_world_tokens", pa.int32()),
    _field("utf8_bytes", pa.int32()),
    _field("units", pa.list_(UNIT_STRUCT)),
])
_INSERTION_STRUCT = pa.struct([
    _field("after_unit_id", pa.int32()),
    _field("self_text_utf8", pa.binary()),
    _field("self_token_ids", pa.list_(pa.int32())),
    _field("n_self_tokens", pa.int32()),
    _field("unsupervised_prefix_tokens", pa.int32()),
    _field("teacher_model", pa.string()),
    _field("finish_reason", pa.string()),
    _field("screening_base_nll_sum", pa.float64()),
    _field("screening_cand_nll_sum", pa.float64()),
    _field("screening_n_tokens", pa.int32()),
])
DEMONSTRATIONS_SCHEMA = pa.schema([
    _field("window_id", pa.string()),
    _field("n_insertions", pa.int32()),
    _field("total_self_tokens", pa.int32()),
    _field("insertions", pa.list_(_INSERTION_STRUCT)),
])
CAPABILITY_PROBES_SCHEMA = pa.schema([
    *[_field(name, pa.string()) for name in (
        "probe_id", "family_id", "split", "probe_type", "language",
    )],
    _field("source", pa.string(), True),
    _field("prefix_units", pa.list_(UNIT_STRUCT)),
    _field("reference_continuation", SINGLE_SEGMENT_STRUCT, True),
    _field("expected_answer", pa.string(), True),
    _field("test_code", pa.string(), True),
    _field("max_gen_tokens", pa.int32()),
])
EVAL_CASES_SCHEMA = pa.schema([
    *[_field(name, pa.string()) for name in (
        "case_id", "mother_case_id", "family_id", "split", "variant_type",
    )],
    _field("variant_note", pa.string(), True),
    _field("language", pa.string()),
    _field("prefix_units", pa.list_(UNIT_STRUCT)),
    _field("good_continuation", SINGLE_SEGMENT_STRUCT, True),
    _field("bad_continuation", SINGLE_SEGMENT_STRUCT, True),
    _field("max_gen_tokens", pa.int32(), True),
])
IDENTITY_LEDGER_SCHEMA = pa.schema([
    _field(name, pa.string(), name in {"recipe_version", "family_basis"})
    for name in ("doc_canonical_sha256", "document_id", "source", "recipe_version",
                 "family_id", "family_basis", "split")
])


def validate_arrow_schema(actual: pa.Schema, expected: pa.Schema, table_name: str) -> list[str]:
    """Compare layouts, including nested field order, types and nullability."""
    errors = []

    def fields(actual_fields, expected_fields, location):
        if [f.name for f in actual_fields] != [f.name for f in expected_fields]:
            errors.append(f"{location}: field names/order differ")
        for a, e in zip(actual_fields, expected_fields):
            if a.name == e.name:
                field(a, e, f"{location}.{e.name}")

    def field(a, e, location):
        if a.nullable != e.nullable:
            errors.append(f"{location}: nullable={a.nullable}, expected {e.nullable}")
        if pa.types.is_struct(a.type) and pa.types.is_struct(e.type):
            fields(a.type, e.type, location)
        elif pa.types.is_list(a.type) and pa.types.is_list(e.type):
            # Parquet calls the list item 'element'; Arrow defaults to 'item'.
            field(a.type.value_field, e.type.value_field, f"{location}[]")
        elif a.type != e.type:
            errors.append(f"{location}: type={a.type}, expected {e.type}")

    fields(actual, expected, table_name)
    return errors


def _nullability_errors(value: Any, field: pa.Field, location: str) -> list[str]:
    if value is None:
        return [] if field.nullable else [f"{location}: required value is null"]
    if pa.types.is_struct(field.type):
        return [error for child in field.type for error in
                _nullability_errors(value.get(child.name), child, f"{location}.{child.name}")]
    if pa.types.is_list(field.type):
        return [error for i, item in enumerate(value) for error in
                ([f"{location}[{i}]: null list element"] if item is None else
                 _nullability_errors(item, field.type.value_field, f"{location}[{i}]"))]
    return []


def write_parquet_table(
    rows: Sequence[dict[str, Any]], schema: pa.Schema, path: Path,
    sort_keys: Sequence[str] | None = None,
) -> None:
    table = pa.Table.from_pylist(list(rows), schema=schema)
    table.validate(full=True)
    # Arrow construction allows nulls in non-nullable fields; reject before IO.
    for i, row in enumerate(table.to_pylist()):
        errors = [error for field in schema for error in
                  _nullability_errors(row[field.name], field, f"row[{i}].{field.name}")]
        if errors:
            raise ValueError("; ".join(errors))
    if sort_keys:
        table = table.sort_by([(key, "ascending") for key in sort_keys])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
