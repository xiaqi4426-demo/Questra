"""Bare Rust tokenizer loading, canonical text, and lossless pilot splitting."""

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .constants import PLAIN_TOKEN_ID_MIN, PLAIN_VOCAB_SIZE


class PlainTokenOutOfRangeError(ValueError):
    """A content encoder emitted an ID outside the plain vocabulary."""


class SplitEquivalenceError(ValueError):
    """Units do not preserve canonical text and its exact token sequence."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_id(namespace: str, version: str, payload: Any) -> str:
    data = json.dumps(
        {"namespace": namespace, "version": version, "payload": payload},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    )
    return sha256_bytes(data.encode("utf-8"))


def build_tokenizer_plain(src_tokenizer_json: Path, dst_plain_json: Path) -> dict[str, Any]:
    data = json.loads(src_tokenizer_json.read_text(encoding="utf-8"))
    vocab_ids = list(data["model"]["vocab"].values())
    if (len(vocab_ids) != PLAIN_VOCAB_SIZE
            or any(type(tid) is not int for tid in vocab_ids)
            or set(vocab_ids) != set(range(PLAIN_VOCAB_SIZE))):
        raise ValueError("model.vocab must have exactly contiguous IDs 0..151642")
    if data.get("normalizer") != {"type": "NFC"}:
        raise ValueError("normalizer must be exactly NFC")
    if any(value is not None for value in (
        data["model"]["dropout"], data["padding"], data["truncation"],
    )):
        raise ValueError("model.dropout, padding and truncation must be null")
    removed = len(data["added_tokens"])
    data["added_tokens"] = []
    serialized = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    dst_plain_json.parent.mkdir(parents=True, exist_ok=True)
    dst_plain_json.write_bytes(serialized.encode("utf-8"))
    return {
        "plain_sha256": sha256_file(dst_plain_json),
        "vocab_size": len(vocab_ids),
        "removed_added_tokens_count": removed,
    }


class PlainTokenizer:
    def __init__(self, path: Path):
        self._tokenizer = Tokenizer.from_file(str(path))
        if self._tokenizer.get_added_tokens_decoder():
            raise ValueError("plain tokenizer must have no added_tokens")
        if self._tokenizer.padding is not None or self._tokenizer.truncation is not None:
            raise ValueError("plain tokenizer padding and truncation must be disabled")
        # Validate the normalizer too: all canonical checks use this Rust backend.
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("normalizer") != {"type": "NFC"}:
            raise ValueError("plain tokenizer normalizer must be exactly NFC")
        if data["model"].get("dropout") is not None:
            raise ValueError("plain tokenizer dropout must be disabled")

    def normalize_text(self, raw_text: str) -> str:
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = self._tokenizer.normalizer.normalize_str(text)
        if self._tokenizer.normalizer.normalize_str(normalized) != normalized:
            raise ValueError("Rust NFC normalization is not idempotent")
        return normalized

    def _check_canonical(self, text: str) -> None:
        if self.normalize_text(text) != text:
            raise SplitEquivalenceError("canonical_text is not LF-normalized and NFC-fixed")

    def canonical_doc_digest(self, canonical_text: str) -> tuple[str, int]:
        """Register the whole canonical document before any splitting/windowing."""
        self._check_canonical(canonical_text)
        data = canonical_text.encode("utf-8")
        return sha256_bytes(data), len(data)

    def encode_plain(self, text: str) -> list[int]:
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        for index, tid in enumerate(ids):
            if not PLAIN_TOKEN_ID_MIN <= tid < PLAIN_VOCAB_SIZE:
                raise PlainTokenOutOfRangeError(
                    f"token index {index}: ID {tid} outside [0, {PLAIN_VOCAB_SIZE})"
                )
        return ids

    def verify_units_equivalence(self, canonical_text: str, units: Sequence[str]) -> list[list[int]]:
        self._check_canonical(canonical_text)
        for index, unit in enumerate(units):
            if not unit:
                raise SplitEquivalenceError(f"unit {index} is empty")
        reconstructed = "".join(units)
        if reconstructed != canonical_text:
            index = _first_mismatch(reconstructed, canonical_text)
            raise SplitEquivalenceError(
                f"text mismatch at character offset {index}: "
                f"units={reconstructed[index:index + 20]!r}, "
                f"canonical={canonical_text[index:index + 20]!r}; "
                f"character lengths units={len(reconstructed)}, canonical={len(canonical_text)}"
            )
        unit_ids = [self.encode_plain(unit) for unit in units]
        actual = [tid for ids in unit_ids for tid in ids]
        expected = self.encode_plain(canonical_text)
        if actual != expected:
            index = _first_mismatch(actual, expected)
            raise SplitEquivalenceError(
                f"token mismatch at index {index}: units={actual[index:index + 8]}, "
                f"canonical={expected[index:index + 8]}; "
                f"token lengths units={len(actual)}, canonical={len(expected)}"
            )
        return unit_ids

    def propose_and_align_units(
        self, canonical_text: str, candidate_boundaries: Sequence[int] | None = None,
        soft_max_tokens: int = 512,
    ) -> tuple[list[str], list[list[int]]]:
        """Offsets are Python character offsets into the whole canonical text.

        Soft length limits never override exact token equivalence. An indivisible
        paragraph may exceed the soft limit; window hard limits belong downstream.
        """
        self._check_canonical(canonical_text)
        if soft_max_tokens < 1:
            raise ValueError("soft_max_tokens must be positive")
        if not canonical_text:
            return [], self.verify_units_equivalence(canonical_text, [])
        if candidate_boundaries is None:
            cuts = [match.end() for match in re.finditer(r"\n(?:[ \t]*\n)*", canonical_text)]
            start = 0
            for end in [*cuts, len(canonical_text)]:
                paragraph = canonical_text[start:end]
                if len(self.encode_plain(paragraph)) > soft_max_tokens:
                    cuts.extend(start + match.end() for match in re.finditer(
                        r'''[。！？]+[”’」』）】》〉〕］｝"')\]}]*|[.!?]+(?=\s|$)''', paragraph
                    ))
                start = end
            cuts = sorted(set(cut for cut in cuts if 0 < cut < len(canonical_text)))
        else:
            cuts = list(candidate_boundaries)
            if (any(type(cut) is not int or not 0 < cut < len(canonical_text) for cut in cuts)
                    or cuts != sorted(set(cuts))):
                raise ValueError("candidate_boundaries must be increasing interior character offsets")

        whole_ids = self.encode_plain(canonical_text)
        aligned = []
        # ponytail: pilot uses whole-document comparisons per cut (quadratic);
        # profile C03 before replacing this with a tokenizer-specific alignment index.
        for cut in cuts:
            proposals = [cut]
            # A cut inside indentation can move back to the preceding newline.
            line_start = canonical_text.rfind("\n", 0, cut) + 1
            if line_start and canonical_text[line_start:cut].strip(" \t") == "":
                proposals.append(line_start)
            following = re.match(r'''[。！？!?“”’「」『』（）【】《》〈〉〔〕［］｛｝"'()\[\]{}]+''', canonical_text[cut:])
            if following:
                proposals.append(cut + following.end())
            whitespace = re.match(r"\s+", canonical_text[cut:])
            if whitespace:
                proposals.append(cut + whitespace.end())
            for position in proposals:
                if not (aligned[-1] if aligned else 0) < position < len(canonical_text):
                    continue
                if self.encode_plain(canonical_text[:position]) + self.encode_plain(canonical_text[position:]) == whole_ids:
                    aligned.append(position)
                    break  # Otherwise omit this cut, merging the adjacent units.

        units = [canonical_text[a:b] for a, b in zip([0, *aligned], [*aligned, len(canonical_text)])]
        # Multiple individually legal cuts still need the full multi-unit check.
        while True:
            try:
                return units, self.verify_units_equivalence(canonical_text, units)
            except SplitEquivalenceError:
                per_unit = [self.encode_plain(unit) for unit in units]
                actual = [tid for ids in per_unit for tid in ids]
                mismatch = _first_mismatch(actual, whole_ids)
                offset = 0
                for index, ids in enumerate(per_unit[:-1]):
                    offset += len(ids)
                    if mismatch <= offset:
                        units[index:index + 2] = [units[index] + units[index + 1]]
                        break
                else:
                    units[-2:] = ["".join(units[-2:])]


def _first_mismatch(actual: Sequence, expected: Sequence) -> int:
    return next((i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
                min(len(actual), len(expected)))
