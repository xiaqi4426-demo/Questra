"""Rank-independent random streams keyed by semantic coordinates."""
import hashlib
import json

import torch


def derive_seed(run_seed: int, phase: str, *, step: int = 0, window_id: str = "",
                boundary_idx: int = 0, candidate_idx: int = 0, token_idx: int = 0,
                stream_tag: str = "default") -> int:
    payload = json.dumps([run_seed, phase, step, window_id, boundary_idx, candidate_idx,
                          token_idx, stream_tag], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") & ((1 << 63) - 1)


def make_generator(run_seed: int, phase: str, *, step: int = 0, window_id: str = "",
                   boundary_idx: int = 0, candidate_idx: int = 0, token_idx: int = 0,
                   stream_tag: str = "default", device: str | torch.device = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(derive_seed(
        run_seed, phase, step=step, window_id=window_id, boundary_idx=boundary_idx,
        candidate_idx=candidate_idx, token_idx=token_idx, stream_tag=stream_tag))
