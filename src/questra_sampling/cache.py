"""Window-owned main KV ranges and per-active-slot private Self tails."""
from dataclasses import dataclass

import torch

from questra_core.protocol import OutputMode


@dataclass
class Row:
    window: int
    state_slot: int
    self_top: torch.Tensor
    world_len: int = 0
    self_len: int = 0  # Visible main Self prefix; frozen in a sibling.
    tail_slot: int | None = None
    tail_len: int = 0
    clock: int = 0
    prev_id: int = 0
    last_world_id: int = 0
    last_g_clock: int | None = None
    mode: int = OutputMode.WORLD
    load_len: int = 0  # Unscored World rows immediately following this fork.


class Pool:
    def __init__(self, model, windows, active, world, self_size, tail, frozen=0):
        self.shape = windows, active, world, self_size, tail
        self.model = model
        c = model.config
        tokens = windows * (world + self_size) + active * tail
        self.keys = model.vocab_legacy.new_empty((len(model.layers), tokens,
            c.num_key_value_heads, c.head_dim), dtype=c.torch_dtype)
        self.values = torch.empty_like(self.keys)
        self.births = torch.empty(tokens, dtype=torch.int32, device=model.device)
        self.states = torch.empty((len(model.layers), windows + active + frozen,
            c.num_attention_heads, c.head_dim, c.head_dim), device=model.device, dtype=torch.float32)

    def empty_row(self, window):
        self.states[:, window].zero_()
        return Row(window, window, self.keys.new_zeros(self.model.config.hidden_size))

    def ranges(self, row, is_self):
        windows, _, world, self_size, tail = self.shape
        start = row.window * (world + self_size)
        if not is_self:
            return start, row.world_len, 0, 0
        base = windows * (world + self_size)
        return start + world, row.self_len, base + (row.tail_slot or 0) * tail, row.tail_len

    def append_address(self, row):
        base, length, extra, used = self.ranges(row, True)
        if row.tail_slot is not None:
            row.tail_len += 1
            return extra + used
        row.self_len += 1
        return base + length
