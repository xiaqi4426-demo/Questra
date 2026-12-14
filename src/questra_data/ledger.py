"""Controlled single-file global document identity ledger (no service required)."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq

from .constants import DOCUMENT_SPLITS, TRAIN_SPLITS
from .schemas import IDENTITY_LEDGER_SCHEMA, validate_arrow_schema, write_parquet_table


@dataclass(frozen=True)
class LedgerRecord:
    doc_canonical_sha256: str
    document_id: str
    source: str
    recipe_version: str | None
    family_id: str
    family_basis: str | None
    split: str

    def __post_init__(self):
        for name, value in asdict(self).items():
            if value is None and name in {"recipe_version", "family_basis"}:
                continue
            if not isinstance(value, str):
                raise ValueError(f"ledger {name} must be a string")
        if self.split not in DOCUMENT_SPLITS:
            raise ValueError(f"invalid ledger split: {self.split}")


def logical_group(split: str) -> str:
    return "TRAIN" if split in TRAIN_SPLITS else split


class IdentityLedger:
    def __init__(self, records: Iterable[LedgerRecord] = ()):
        # Loading preserves conflicts so the acceptance validator can report them.
        self.records = list(records)

    @classmethod
    def load(cls, path: Path) -> "IdentityLedger":
        path = Path(path)
        if path.suffix == ".parquet":
            table = pq.ParquetFile(path).read()
            errors = validate_arrow_schema(table.schema, IDENTITY_LEDGER_SCHEMA, "identity_ledger")
            if errors:
                raise ValueError("; ".join(errors))
            rows = table.to_pylist()
        else:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        return cls(LedgerRecord(**row) for row in rows)

    def save_jsonl(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(asdict(record), sort_keys=True, ensure_ascii=False)
                                + "\n" for record in self.records), encoding="utf-8")

    def save_parquet(self, path: Path) -> None:
        write_parquet_table([asdict(record) for record in self.records], IDENTITY_LEDGER_SCHEMA,
                            path, sort_keys=IDENTITY_LEDGER_SCHEMA.names)

    def add_record(self, record: LedgerRecord) -> None:
        group = logical_group(record.split)
        # ponytail: linear pilot-ledger scan; index identities if ingestion throughput requires.
        for existing in self.records:
            existing_group = logical_group(existing.split)
            if existing.document_id == record.document_id:
                if existing.family_id != record.family_id or existing.doc_canonical_sha256 != record.doc_canonical_sha256:
                    raise ValueError(
                        f"document_id {record.document_id} conflicts on family_id or doc_canonical_sha256"
                    )
            if existing_group == group:
                if (existing.doc_canonical_sha256 == record.doc_canonical_sha256
                        and existing.document_id != record.document_id):
                    raise ValueError(
                        f"doc_canonical_sha256 {record.doc_canonical_sha256} duplicated in {group} "
                        f"under distinct document_ids: {existing.document_id} / {record.document_id}"
                    )
                continue
            for key in ("family_id", "doc_canonical_sha256"):
                if getattr(existing, key) == getattr(record, key):
                    raise ValueError(f"{key} crosses {existing_group} / {group}: "
                                     f"{getattr(record, key)}")
        self.records.append(record)

    def find_conflicts(self) -> list[str]:
        conflicts: list[str] = []
        seen: dict[tuple[str, str], set[str]] = {}
        by_group_sha: dict[tuple[str, str], set[str]] = {}
        by_doc: dict[str, set[tuple[str, str]]] = {}
        for record in self.records:
            group = logical_group(record.split)
            for key in ("family_id", "doc_canonical_sha256"):
                seen.setdefault((key, getattr(record, key)), set()).add(group)
            by_group_sha.setdefault((group, record.doc_canonical_sha256), set()).add(record.document_id)
            by_doc.setdefault(record.document_id, set()).add((record.family_id, record.doc_canonical_sha256))
        for (key, value), groups in sorted(seen.items()):
            if len(groups) > 1:
                conflicts.append(f"{key} {value} crosses logical groups {', '.join(sorted(groups))}")
        for (group, digest), doc_ids in sorted(by_group_sha.items()):
            if len(doc_ids) > 1:
                conflicts.append(
                    f"doc_canonical_sha256 {digest} in {group} has multiple document_ids: "
                    f"{', '.join(sorted(doc_ids))}"
                )
        for doc_id, identities in sorted(by_doc.items()):
            if len(identities) > 1:
                conflicts.append(f"document_id {doc_id} has conflicting (family_id, doc_canonical_sha256) entries")
        return conflicts
