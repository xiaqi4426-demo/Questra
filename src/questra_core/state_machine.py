"""Differentiable two-phase cuts: compute one G, then commit/fork real tokens."""
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal
import torch

from .protocol import OutputMode
from .ops.split_vocab_head import start_prob_from_stats, world_vdoc_nll

KV = tuple[tuple[torch.Tensor, torch.Tensor], ...]


@dataclass(frozen=True)
class CutState:
    prev_id: int
    last_world_id: int
    mode: OutputMode
    clock: int
    last_g_clock: int | None
    world_kv: KV
    self_kv: KV
    world_birth_clocks: list[int]
    self_birth_clocks: list[int]
    self_top_h: torch.Tensor
    world_layer_inputs: tuple[torch.Tensor, ...]
    self_layer_inputs: tuple[torch.Tensor, ...]
    gdn_states: tuple[torch.Tensor, ...]
    terminated: bool = False

    @property
    def g_prev_id(self) -> int:
        return self.last_world_id if self.mode == OutputMode.WORLD else self.prev_id


@dataclass(frozen=True)
class ComputedG:
    cut_clock: int
    mode: OutputMode
    last_world_id: int
    g_hidden: torch.Tensor
    post_gdn_states: tuple[torch.Tensor, ...]
    world_kv: KV
    self_kv: KV
    self_top_h: torch.Tensor
    world_birth_clocks: list[int]
    self_birth_clocks: list[int]
    world_layer_inputs: tuple[torch.Tensor, ...]
    self_layer_inputs: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class BoundaryDecision:
    computed: ComputedG
    p_start: torch.Tensor
    world_vdoc_nll: torch.Tensor
    target_count: int
    no_self_state: CutState
    write_self_state: CutState
    head_stats: tuple[torch.Tensor, ...]


def _plain(model, token_id):
    if type(token_id) is not int or not 0 <= token_id < model.config.plain_vocab_size:
        raise ValueError("content requires a plain BPE token ID")


def init_cut_state(model, first_world_token_id, *, backend="auto"):
    _plain(model, first_world_token_id)
    with torch.autocast(device_type=model.device.type, enabled=False):
        wkv, wh = model.content_stream([first_world_token_id], [0], backend=backend)
        skv, sh = model.content_stream([], [], is_self=True, world_kv=wkv,
                                      world_birth=[0], world_end=[], backend=backend)
    c = model.config
    states = tuple(model.vocab_legacy.new_zeros((c.num_attention_heads, c.head_dim, c.head_dim), dtype=torch.float32)
                   for _ in model.layers)
    return CutState(first_world_token_id, first_world_token_id, OutputMode.WORLD, 1, None,
                    wkv, skv, [0], [], sh[-1], wh, sh, states)


def compute_g(model, state: CutState, *, backend="auto"):
    if not isinstance(state, CutState):
        raise TypeError("compute_g requires CutState (G not yet computed)")
    if state.terminated:
        raise ValueError("EOS is terminal; no subsequent G")
    with torch.autocast(device_type=model.device.type, enabled=False):
        hidden, states, _ = model.g_forward(
            [state.g_prev_id], [state.mode], [state.clock],
            [0 if state.last_g_clock is None else state.clock - state.last_g_clock],
            state.world_kv, state.self_kv, state.world_birth_clocks, state.self_birth_clocks,
            [len(state.world_birth_clocks)], [len(state.self_birth_clocks)], state.self_top_h,
            initial_gdn_states=state.gdn_states, backend=backend)
    return ComputedG(state.clock, state.mode, state.last_world_id, hidden, states, state.world_kv, state.self_kv,
                     state.self_top_h, state.world_birth_clocks.copy(), state.self_birth_clocks.copy(),
                     state.world_layer_inputs, state.self_layer_inputs)


def _append_content(model, state, token_id, is_self, backend):
    kv_old = state.self_kv if is_self else state.world_kv
    h_old = state.self_layer_inputs if is_self else state.world_layer_inputs
    births = state.self_birth_clocks if is_self else state.world_birth_clocks
    position = model.ints([len(births)])
    clock = model.ints([state.clock])
    content_clocks = model.ints(births + [state.clock])
    x = model.embed_tokens(model.ints([token_id]))
    kvs, inputs = [], []
    for i, layer in enumerate(model.layers):
        inputs.append(torch.cat((h_old[i], x), dim=0))
        k, v = layer.kv(x, position)
        kv = (torch.cat((kv_old[i][0], k), dim=0), torch.cat((kv_old[i][1], v), dim=0))
        kvs.append(kv)
        if i == len(model.layers) - 1:
            break
        x = x + layer.attention(x, kv, position, clock, content_clocks, position + 1,
                                path="ss" if is_self else "ww", backend=backend)
        if is_self and model.config.enable_sw:
            end = model.ints([len(state.world_birth_clocks)])
            x = x + layer.attention(x, state.world_kv[i], end - 1, clock,
                                    model.ints(state.world_birth_clocks), end, path="sw", backend=backend)
        x = x + layer.ffn(layer.post_attention_layernorm(x))
    return tuple(kvs), tuple(inputs)


def commit_token(model, computed: ComputedG, token_id: int, *,
                 kind: Literal["world", "self", "to_self", "to_world", "eos"], backend="auto"):
    if not isinstance(computed, ComputedG):
        raise TypeError("commit_token requires ComputedG (G already computed)")
    c = model.config
    if kind not in ("world", "self", "to_self", "to_world", "eos"):
        raise ValueError("unknown token kind")
    required_mode = OutputMode.SELF if kind in ("self", "to_world") else OutputMode.WORLD
    if computed.mode != required_mode:
        raise ValueError("token kind differs from current output mode")
    if kind in ("world", "self"):
        _plain(model, token_id)
    elif type(token_id) is not int or token_id != {
        "to_self": c.to_self_token_id, "to_world": c.to_world_token_id, "eos": c.eos_token_id
    }[kind]:
        raise ValueError("control token ID does not match kind")
    # Prefix tensors stay read-only and shared; clock lists belong to this branch.
    last_world_id = token_id if kind == "world" else computed.last_world_id
    state = CutState(token_id, last_world_id, computed.mode, computed.cut_clock, computed.cut_clock,
                     computed.world_kv, computed.self_kv, computed.world_birth_clocks.copy(),
                     computed.self_birth_clocks.copy(), computed.self_top_h,
                     computed.world_layer_inputs, computed.self_layer_inputs, computed.post_gdn_states)
    if kind in ("world", "self"):
        with torch.autocast(device_type=model.device.type, enabled=False):
            kv, inputs = _append_content(model, state, token_id, kind == "self", backend)
        if kind == "world":
            state = replace(state, world_kv=kv, world_layer_inputs=inputs,
                            world_birth_clocks=state.world_birth_clocks + [state.clock])
        else:
            state = replace(state, self_kv=kv, self_layer_inputs=inputs, self_top_h=inputs[-1],
                            self_birth_clocks=state.self_birth_clocks + [state.clock])
    if kind == "to_self":
        state = replace(state, mode=OutputMode.SELF)
    elif kind == "to_world":
        state = replace(state, mode=OutputMode.WORLD)
    return replace(state, clock=state.clock if kind == "eos" else state.clock + 1, terminated=kind == "eos")


def apply_force_return_world(state: CutState):
    if not isinstance(state, CutState):
        raise TypeError("force return must precede compute_g")
    if state.mode != OutputMode.SELF or state.terminated:
        raise ValueError("force return requires live SELF mode")
    # A forced return follows at least one newly written Self content token.
    if not state.self_birth_clocks or state.self_birth_clocks[-1] != state.clock - 1:
        raise ValueError("m=0 must commit a real to_world token")
    return replace(state, mode=OutputMode.WORLD)


def apply_external_load(model, state: CutState, token_ids: Sequence[int] | int, *, backend="auto") -> CutState:
    """Append World content at real clocks without advancing GDN."""
    if not isinstance(state, CutState):
        raise TypeError("external load must precede compute_g")
    if state.mode != OutputMode.WORLD or state.terminated:
        raise ValueError("external load requires live WORLD mode")
    ids = (token_ids,) if type(token_ids) is int else tuple(token_ids)
    if not ids:
        raise ValueError("content requires nonempty plain token IDs")
    with torch.autocast(device_type=model.device.type, enabled=False):
        for token_id in ids:
            _plain(model, token_id)
            kv, inputs = _append_content(model, state, token_id, is_self=False, backend=backend)
            state = replace(state, prev_id=token_id, last_world_id=token_id, clock=state.clock + 1,
                            world_kv=kv, world_layer_inputs=inputs,
                            world_birth_clocks=state.world_birth_clocks + [state.clock])
    return state


def fork_boundary_decision(model, boundary_cut: CutState, next_world_token_id: int, *, backend="auto"):
    if boundary_cut.mode != OutputMode.WORLD:
        raise ValueError("a boundary decision requires WORLD mode")
    _plain(model, next_world_token_id)
    computed = compute_g(model, boundary_cut, backend=backend)
    stats = model.compute_head_stats(computed.g_hidden, [next_world_token_id])
    nll, count = world_vdoc_nll(stats)
    return BoundaryDecision(computed, start_prob_from_stats(stats), nll, count,
                            commit_token(model, computed, next_world_token_id, kind="world", backend=backend),
                            commit_token(model, computed, model.config.to_self_token_id, kind="to_self", backend=backend),
                            stats)
