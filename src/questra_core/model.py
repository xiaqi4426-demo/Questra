"""v0.4 World/Self content and G prediction streams sharing one backbone."""
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import QuestraConfig
from .protocol import PackedWindow, LossDomain
from .buckets import distance_to_bucket_tensor
from .ops.event_bias_attn import event_bias_attention
from .ops.gdn import _validate_seq_lengths, gated_delta_net_recurrence, segmented_gdn
from .ops.split_vocab_head import _check_stamps, _stamp, split_vocab_head_stats


class Qwen3RMSNorm(nn.Module):
    def __init__(self, shape, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape, dtype=torch.float32))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return normed * self.weight.to(x.dtype)


class _StepWeightCache:
    def __init__(self):
        self.depth = 0
        self.entries = {}
        self.tracked = {}

    _stamp = staticmethod(_stamp)

    def verify(self):
        for param, stamp in self.tracked.items():
            if self._stamp(param) != stamp:
                raise RuntimeError("parameter changed during step_weight_cache")

    def _record_one(self, param):
        stamp = self._stamp(param)
        recorded = self.tracked.get(param)
        if recorded is not None and recorded != stamp:
            if self.depth:
                raise RuntimeError("parameter changed during step_weight_cache")
            self.entries.clear()
            self.tracked.clear()
        self.tracked[param] = stamp
        return stamp

    def track(self, *params):
        for param in params:
            if param is not None:
                self._record_one(param)

    def bf16(self, param):
        stamp = self._record_one(param)
        entry = self.entries.get(param)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        view = param.detach().to(torch.bfloat16)
        self.entries[param] = stamp, view
        return view


def _mm_bf16_fp32_acc(a, b):
    if a.is_cuda and a.dtype == b.dtype == torch.bfloat16:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


class _MasterLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, wc, bc, dtype, tracked):
        xc = x.to(dtype)
        wc = weight.to(dtype) if wc is None else wc
        bc = bias.to(dtype) if bc is None and bias is not None else bc
        ctx.save_for_backward(xc, wc)
        ctx.x_dtype = x.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.stamps = tuple((p, _stamp(p)) for p in (weight, bias) if p is not None) if tracked else ()
        return F.linear(xc, wc, bc)

    @staticmethod
    def backward(ctx, dy):
        _check_stamps(ctx.stamps)
        xc, wc = ctx.saved_tensors
        dx = dw = db = None
        with torch.autocast(dy.device.type, enabled=False):
            dy_c = dy.to(wc.dtype)
            if ctx.needs_input_grad[0]:
                dx = F.linear(dy_c, wc.T).to(ctx.x_dtype)
            if ctx.needs_input_grad[1]:
                dw = _mm_bf16_fp32_acc(dy_c.reshape(-1, wc.shape[0]).T,
                                       xc.reshape(-1, wc.shape[1])).to(ctx.weight_dtype)
            if ctx.needs_input_grad[2]:
                db = dy.reshape(-1, wc.shape[0]).sum(0, dtype=torch.float32).to(ctx.bias_dtype)
        return dx, dw, db, None, None, None, None


class MasterLinear(nn.Linear):
    """FP32 parameter storage, explicitly rounded compute operands."""
    def __init__(self, in_features, out_features, dtype, bias=False):
        super().__init__(in_features, out_features, bias=bias, dtype=torch.float32)
        self.compute_dtype = dtype
        self._weight_cache = None

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            if 0 in x.shape[:-1] and x.shape[-1] == self.in_features:
                out = x.new_empty((*x.shape[:-1], self.out_features), dtype=self.compute_dtype)
                out = out + x.sum().to(out.dtype)
                trainable = self.weight.requires_grad or (self.bias is not None and self.bias.requires_grad)
                if torch.is_grad_enabled() and not out.requires_grad and trainable:
                    out.requires_grad_()
                return out
            cache = self._weight_cache
            wc = bc = None
            if cache is not None:
                if self.compute_dtype == torch.bfloat16:
                    wc = cache.bf16(self.weight)
                    bc = cache.bf16(self.bias) if self.bias is not None else None
                else:
                    cache.track(self.weight, self.bias)
            return _MasterLinear.apply(x, self.weight, self.bias, wc, bc, self.compute_dtype, cache is not None)


class _EmbedRows(torch.autograd.Function):
    """Gather from a rounded view, then sum repeated IDs directly in master precision."""
    @staticmethod
    def forward(ctx, master, cached, ids, dtype, tracked):
        ctx.save_for_backward(ids)
        ctx.shape, ctx.dtype = master.shape, master.dtype
        ctx.stamps = ((master, _stamp(master)),) if tracked else ()
        return (master if cached is None else cached)[ids].to(dtype)

    @staticmethod
    def backward(ctx, dy):
        _check_stamps(ctx.stamps)
        ids, = ctx.saved_tensors
        grad = dy.new_zeros(ctx.shape, dtype=ctx.dtype)
        grad.index_add_(0, ids, dy.to(grad.dtype))
        return grad, None, None, None, None


def _visible_rows(ends):
    if isinstance(ends, torch.Tensor):
        ends = ends.tolist()
    return tuple(i for i, end in enumerate(ends) if int(end) > 0)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, positions, theta=1_000_000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1]))
    freq = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((freq, freq), dim=-1)[:, None, :]
    return x * angles.cos().to(x.dtype) + rotate_half(x) * angles.sin().to(x.dtype)


class SelfMod(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.down = MasterLinear(c.hidden_size, c.r_mod, torch.float32)
        self.up = MasterLinear(c.r_mod, 2 * c.hidden_size, torch.float32)
        self.gate_w = nn.Parameter(torch.zeros(2 * c.hidden_size))
        self.gate_b = nn.Parameter(torch.zeros(()))

    def forward(self, dbar, self_h, indices, norm, *, active_rows=None):
        rows = (indices >= 0).nonzero(as_tuple=True)[0] if active_rows is None else active_rows
        if not rows.numel():
            return dbar
        sbar = norm(self_h[indices[rows]])
        return dbar.index_copy(0, rows, self.apply_normalized(dbar[rows], sbar))

    def apply_normalized(self, x, top):
        gamma, beta = self.up(self.down(top)).chunk(2, dim=-1)
        alpha = torch.sigmoid(torch.cat((x.float(), top.float()), -1) @ self.gate_w + self.gate_b)
        return (x.float() * (1 + alpha[..., None] * gamma) + alpha[..., None] * beta).to(x.dtype)


class GDN(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, h, kv, dh = c.hidden_size, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.config = c
        self.q_proj = MasterLinear(d, h * dh, c.torch_dtype)
        self.k_proj = MasterLinear(d, kv * dh, c.torch_dtype)
        self.v_proj = MasterLinear(d, kv * dh, c.torch_dtype)
        self.eta_proj = MasterLinear(d, h, torch.float32, bias=True)
        self.rho_proj = MasterLinear(d, h, torch.float32, bias=True)
        self.A_log = nn.Parameter(torch.zeros(h))
        self.kappa = nn.Parameter(torch.zeros(h, 60))
        self.out_norm = Qwen3RMSNorm((h, dh), c.rms_norm_eps)
        self.out_gate_down = MasterLinear(d, c.r_gdn_gate, torch.float32)
        self.out_gate_up = MasterLinear(c.r_gdn_gate, h * dh, torch.float32)
        self.alpha_gg = nn.Parameter(torch.zeros(()))

    @property
    def dt_bias(self):
        return self.rho_proj.bias

    def forward(self, x, delta_tau, initial_state, backend, *, seq_lengths=None,
                _buckets=None, _valid_mask=None, segments=None):
        with torch.autocast(device_type=x.device.type, enabled=False):
            c = self.config
            if x.ndim not in (2, 3) or x.shape[-1] != c.hidden_size:
                raise ValueError(f"GDN expected x[..., {c.hidden_size}] with 2D or 3D shape")
            buckets = distance_to_bucket_tensor(delta_tau).long() if _buckets is None else _buckets
            if buckets.shape != x.shape[:-1]:
                raise ValueError("delta_tau shape must match GDN batch/time dimensions")
            empty_batch = x.shape[-2] == 0
            if seq_lengths is not None:
                expected_b = 1 if x.ndim == 2 else x.shape[0]
                seq_lengths = _validate_seq_lengths(seq_lengths, expected_b, x.shape[-2])
                empty_batch = empty_batch or not any(seq_lengths)
            valid = _valid_mask
            if valid is None and seq_lengths is not None and any(n != x.shape[-2] for n in seq_lengths):
                lengths = torch.as_tensor(seq_lengths, dtype=torch.long, device=x.device)
                valid = torch.arange(x.shape[-2], device=x.device)[None, :] < lengths[:, None]
            if empty_batch:
                h, kv, dh = c.num_attention_heads, c.num_key_value_heads, c.head_dim
                prefix = x.shape[:-1]
                zero_q = x.new_zeros((*prefix, h, dh), dtype=c.torch_dtype)
                zero_kv = x.new_zeros((*prefix, kv, dh), dtype=c.torch_dtype)
                zero_g = x.new_zeros((*prefix, h), dtype=torch.float32)
                _, state = gated_delta_net_recurrence(
                    zero_q, zero_kv, zero_kv, zero_g, zero_g, initial_state,
                    backend=backend, state_layout=c.state_layout, _valid_mask=valid,
                )
                out = x.new_zeros((*prefix, h * dh), dtype=c.torch_dtype) + x.reshape(-1)[:0].sum().to(c.torch_dtype)
                if torch.is_grad_enabled() and not out.requires_grad and any(p.requires_grad for p in self.parameters()):
                    out.requires_grad_()
                return out, state
            if x.ndim == 3 and x.device.type == "cpu" and seq_lengths is not None:
                # Match the per-sequence CPU reference GEMM and VJP, including short rows.
                expected = (len(x), c.num_attention_heads, c.head_dim, c.head_dim)
                if initial_state is not None and initial_state.shape != expected:
                    raise ValueError(f"initial_state requires {expected} in {c.state_layout} layout")
                results = [self.forward(x[i, :n], delta_tau[i, :n],
                                        None if initial_state is None else initial_state[i], backend,
                                        _buckets=buckets[i, :n])
                           for i, n in enumerate(seq_lengths)]
                out = torch.stack([F.pad(z, (0, 0, 0, x.shape[1] - len(z))) for z, _ in results])
                return out, torch.stack([last for _, last in results])
            if valid is not None:
                x = x.masked_fill(~(valid[0] if x.ndim == 2 else valid)[..., None], 0)
            q, k, v, log_rho, eta = self.projections(x, buckets)
            if segments is None:
                raw, state = gated_delta_net_recurrence(q, k, v, log_rho, eta, initial_state,
                                                       backend=backend, state_layout=c.state_layout,
                                                       _valid_mask=valid)
            else:
                raw = segmented_gdn(q, k, v, log_rho, eta, *segments, backend=backend)
                state = None
            return self.output(x, raw), state

    def projections(self, x, buckets):
        c = self.config
        q = self.q_proj(x).unflatten(-1, (c.num_attention_heads, c.head_dim))
        k = self.k_proj(x).unflatten(-1, (c.num_key_value_heads, c.head_dim))
        v = self.v_proj(x).unflatten(-1, (c.num_key_value_heads, c.head_dim))
        eta = torch.sigmoid(self.eta_proj(x))
        log_rho = -self.A_log.exp() * F.softplus(self.rho_proj(x) + self.kappa.T[buckets])
        return q, k, v, log_rho, eta

    def output(self, x, raw):
        normalized = self.out_norm(raw.to(self.config.torch_dtype)).flatten(-2)
        gate = 2 * torch.sigmoid(self.out_gate_up(self.out_gate_down(x)))
        return (normalized.float() * gate).to(self.config.torch_dtype)


class QuestraLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.config = c
        d, h, dh = c.hidden_size, c.num_attention_heads, c.head_dim
        self.input_layernorm = Qwen3RMSNorm(d, c.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(d, c.rms_norm_eps)
        self.q_proj = MasterLinear(d, h * dh, c.torch_dtype)
        self.k_proj = MasterLinear(d, c.num_key_value_heads * dh, c.torch_dtype)
        self.v_proj = MasterLinear(d, c.num_key_value_heads * dh, c.torch_dtype)
        self.o_proj = MasterLinear(h * dh, d, c.torch_dtype)
        self.q_norm = Qwen3RMSNorm(dh, c.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(dh, c.rms_norm_eps)
        self.gate_proj = MasterLinear(d, c.intermediate_size, c.torch_dtype)
        self.up_proj = MasterLinear(d, c.intermediate_size, c.torch_dtype)
        self.down_proj = MasterLinear(c.intermediate_size, d, c.torch_dtype)
        self.gdn = GDN(c)
        self.mod = SelfMod(c)
        self.gs_event_bias = nn.Parameter(torch.zeros(h, 60))
        self.gw_event_bias = nn.Parameter(torch.zeros(h, 60))
        self.ss_event_bias = nn.Parameter(torch.zeros(h, 60)) if index < c.num_hidden_layers - 1 else None
        for prefix in ("gs", "sw"):
            active = prefix == "gs" or index < c.num_hidden_layers - 1
            for name, ni, no in (("q_a", d, c.r_qo), ("q_b", c.r_qo, h * dh),
                                 ("o_a", h * dh, c.r_qo), ("o_b", c.r_qo, d)):
                setattr(self, f"{prefix}_{name}", MasterLinear(ni, no, c.torch_dtype) if active else None)
            setattr(self, f"{prefix}_gate_w", nn.Parameter(torch.zeros(h, d)) if active else None)
            setattr(self, f"{prefix}_gate_b", nn.Parameter(torch.zeros(h)) if active else None)
        self.sw_event_bias = nn.Parameter(torch.zeros(h, 60)) if index < c.num_hidden_layers - 1 else None

    def kv(self, x, positions):
        c = self.config
        xbar = self.input_layernorm(x)
        k = self.k_norm(self.k_proj(xbar).reshape(-1, c.num_key_value_heads, c.head_dim))
        v = self.v_proj(xbar).reshape(-1, c.num_key_value_heads, c.head_dim)
        return apply_rope(k, positions, c.rope_theta), v

    def attention(self, x, kv, positions, q_clock, k_clock, end, *, path, backend, validate: bool = True,
                  active_rows=None, visible_rows=None, prefix_len=None, prefix_end=None, **intervals):
        cross = path in ("gs", "sw")
        original_x = x
        rows = None
        if cross:
            rows = (end > 0).nonzero(as_tuple=True)[0] if active_rows is None else active_rows
            if not rows.numel():
                return torch.zeros_like(x)
            x, positions, q_clock, end = x[rows], positions[rows], q_clock[rows], end[rows]
            visible_rows = range(len(x))
            if prefix_end is not None:
                prefix_end = prefix_end[rows]
        if prefix_end is not None:
            if prefix_len is not None:
                intervals.update(prefix_k=kv[0][:prefix_len], prefix_v=kv[1][:prefix_len],
                                 prefix_k_clock=k_clock[:prefix_len])
                kv = kv[0][prefix_len:], kv[1][prefix_len:]
                k_clock = k_clock[prefix_len:]
            intervals["prefix_visible_end"] = prefix_end
            end = end - prefix_end
        xbar, query = self.attention_query(x, positions, path)
        out = self.attention_values(query, kv, q_clock, k_clock, end, path=path, backend=backend,
                                    validate=validate, visible_rows=visible_rows, **intervals)
        projected = self.attention_output(xbar, out, path)
        return torch.zeros_like(original_x).index_copy(0, rows, projected) if cross else projected

    def attention_values(self, query, kv, q_clock, k_clock, end, *, path, backend, **intervals):
        bias = None if path == "ww" or not self.config.enable_event_bias else getattr(self, f"{path}_event_bias")
        return event_bias_attention(query, *kv, q_clock, k_clock, end, bias,
                                    backend=backend, causal_ww=path == "ww", **intervals)

    def attention_query(self, x, positions, path):
        c = self.config
        xbar = self.input_layernorm(x)
        query = self.q_proj(xbar)
        if path in ("gs", "sw"):
            query = query + getattr(self, f"{path}_q_b")(getattr(self, f"{path}_q_a")(xbar))
        query = apply_rope(self.q_norm(query.reshape(-1, c.num_attention_heads, c.head_dim)), positions, c.rope_theta)
        return xbar, query

    def attention_output(self, xbar, out, path):
        c = self.config
        if path in ("gs", "sw"):
            a = F.linear(xbar.float(), getattr(self, f"{path}_gate_w"), getattr(self, f"{path}_gate_b"))
            gate = torch.tanh(a) if c.gate_route == "route_a" else torch.sigmoid(a)
            out = (out.float() * gate[..., None]).to(c.torch_dtype)
        flat = out.flatten(1)
        projected = self.o_proj(flat)
        if path in ("gs", "sw"):
            projected = projected + getattr(self, f"{path}_o_b")(getattr(self, f"{path}_o_a")(flat))
        return projected

    def ffn(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def add_gdn(self, g, output):
        update = torch.tanh(self.gdn.alpha_gg) * self.o_proj(output).float()
        return g + update.to(self.config.torch_dtype)

    def prediction_ffn(self, g, self_norm, sources):
        x = self.post_attention_layernorm(g)
        if self.config.enable_self_mod:
            for top, indices, rows in sources:
                x = self.mod(x, top, indices, self_norm, active_rows=rows)
        return g + self.ffn(x)


@dataclass
class SequenceForwardOutput:
    g_hidden: torch.Tensor
    final_gdn_states: tuple[torch.Tensor, ...]
    world_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    self_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    self_top_h: torch.Tensor
    layer_hiddens: dict | None = None
    observables: dict | None = None


@dataclass
class PackedForwardOutput:
    g_hidden: torch.Tensor
    world_kv: tuple
    self_kv: tuple
    self_top_h: torch.Tensor
    head_stats: tuple
    world_nll: torch.Tensor
    self_nll: torch.Tensor
    p_start: torch.Tensor
    logq: torch.Tensor
    observables: dict | None = None


class QuestraModel(nn.Module):
    def __init__(self, config: QuestraConfig):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.runtime_head_chunk_size: int | None = None
        self._weight_cache = None
        d = config.hidden_size
        self.vocab_legacy = nn.Parameter(torch.empty(config.v_doc_size, d, dtype=torch.float32))
        self.vocab_switch = nn.Parameter(torch.empty(2, d, dtype=torch.float32))
        self.vocab_reserved = nn.Parameter(torch.empty(config.reserved_size, d, dtype=torch.float32), requires_grad=False)
        self.b_to_self = nn.Parameter(torch.zeros(()))
        self.b_to_world = nn.Parameter(torch.zeros(()))
        self.e_pred = nn.Parameter(torch.zeros(d))
        self.e_mode = nn.Parameter(torch.zeros(2, d))
        self.self_mod_norm = Qwen3RMSNorm(d, config.rms_norm_eps)
        self.layers = nn.ModuleList(QuestraLayer(config, i) for i in range(config.num_hidden_layers))
        self.final_norm = Qwen3RMSNorm(d, config.rms_norm_eps)
        # Bare construction is useful for bundle loading; route A overwrites every parameter.
        nn.init.normal_(self.vocab_legacy, std=0.02)
        nn.init.normal_(self.vocab_switch, std=0.02)
        nn.init.normal_(self.vocab_reserved, std=0.02)

    @property
    def device(self):
        return self.vocab_legacy.device

    def ints(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.long)

    def begin_step_weight_cache(self, *, direct_grad_accum: bool = False,
                                keep_zero_linear_grad: bool = False):
        """The historical gradient flags are accepted by older training callers."""
        if self._weight_cache is not None:
            return
        self._weight_cache = _StepWeightCache()
        for module in self.modules():
            if isinstance(module, MasterLinear):
                module._weight_cache = self._weight_cache

    def _clear_weight_cache(self):
        if self._weight_cache is not None:
            self._weight_cache.entries.clear()
            self._weight_cache.tracked.clear()
            self._weight_cache = None
            for module in self.modules():
                if isinstance(module, MasterLinear):
                    module._weight_cache = None

    def invalidate_weight_cache(self):
        if self._weight_cache is not None and self._weight_cache.depth:
            raise RuntimeError("cannot invalidate active step_weight_cache")
        self._clear_weight_cache()

    @contextmanager
    def step_weight_cache(self, *, direct_grad_accum: bool = False,
                          keep_zero_linear_grad: bool = False):
        self.begin_step_weight_cache()
        cache = self._weight_cache
        cache.depth += 1
        exc_raised = False
        try:
            yield
        except BaseException:
            exc_raised = True
            raise
        finally:
            cache.depth -= 1
            try:
                if not exc_raised and not cache.depth:
                    cache.verify()
            finally:
                if not cache.depth and self._weight_cache is cache:
                    self._clear_weight_cache()

    def _before_weight_change(self):
        if self._weight_cache is not None and self._weight_cache.depth:
            raise RuntimeError("parameter changed during step_weight_cache")
        self.invalidate_weight_cache()

    def _apply(self, fn, recurse=True):
        self._before_weight_change()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self._before_weight_change()
        return super()._load_from_state_dict(*args, **kwargs)

    def _vocab_compute_views(self, dtype):
        cache = self._weight_cache
        if cache is not None:
            if dtype == self.config.torch_dtype == torch.bfloat16:
                return cache.bf16(self.vocab_legacy), cache.bf16(self.vocab_switch)
            cache.track(self.vocab_legacy, self.vocab_switch)
        return None, None

    def embed_tokens(self, token_ids, *, validate: bool = True):
        if not torch.is_grad_enabled() and isinstance(token_ids, torch.Tensor) and not validate:
            # Both gathers have fixed shapes, including during CUDA graph capture.
            ids = token_ids.long()
            n = self.config.v_doc_size
            legacy, switch = self._vocab_compute_views(self.config.torch_dtype)
            legacy = self.vocab_legacy if legacy is None else legacy
            switch = self.vocab_switch if switch is None else switch
            return torch.where((ids < n)[..., None], legacy[ids.clamp_max(n - 1)],
                               switch[(ids - n).clamp_min(0)]).to(self.config.torch_dtype)
        token_rows = None
        if isinstance(token_ids, (list, tuple)):
            ordinary, switches = [], []
            for i, token in enumerate(token_ids):
                (ordinary if int(token) < self.config.v_doc_size else switches).append(i)
            token_rows = self.ints(ordinary), self.ints(switches)
            token_ids = self.ints(token_ids)
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("token_ids must be integers")
        if validate and bool(((token_ids < 0) | (token_ids >= self.config.v_doc_size + 2)).any()):
            raise ValueError("reserved or out-of-range input token ID")
        dtype = self.config.torch_dtype
        cache = self._weight_cache
        flat = token_ids.flatten().long()
        if token_rows is None:
            ordinary = flat < self.config.v_doc_size
            token_rows = ordinary.nonzero().flatten(), (~ordinary).nonzero().flatten()
        out = self.vocab_legacy.new_empty((len(flat), self.config.hidden_size), dtype=dtype)
        for rows, master, offset in zip(token_rows, (self.vocab_legacy, self.vocab_switch),
                                        (0, self.config.v_doc_size)):
            if rows.numel():
                view = None
                if cache is not None:
                    if dtype == torch.bfloat16:
                        view = cache.bf16(master)
                    else:
                        cache.track(master)
                values = _EmbedRows.apply(master, view, flat[rows] - offset, dtype, cache is not None)
                out.index_copy_(0, rows, values)
        if not len(flat) and torch.is_grad_enabled() and (self.vocab_legacy.requires_grad or self.vocab_switch.requires_grad):
            out.requires_grad_()
        return out.reshape(*token_ids.shape, self.config.hidden_size)

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = bool(enabled)

    def _content_layer(self, layer, x, positions, clocks, world_kv, world_birth,
                       world_end, sw_rows, intervals, *, is_self, backend):
        # Layer and all per-layer inputs are arguments, never loop closures.
        with torch.autocast(device_type=self.device.type, enabled=False):
            kv = layer.kv(x, positions)
            x = x + layer.attention(x, kv, positions, clocks, clocks, positions + 1,
                                    path="ss" if is_self else "ww", backend=backend, validate=False,
                                    visible_rows=range(len(x)), full_causal_ww=not is_self, **intervals)
            if is_self and self.config.enable_sw:
                x = x + layer.attention(x, world_kv, world_end - 1, clocks, world_birth,
                                        world_end, path="sw", backend=backend, validate=False, active_rows=sw_rows)
            x = x + layer.ffn(layer.post_attention_layernorm(x))
            return x, kv

    def content_stream(self, token_ids, birth, *, is_self=False, world_kv=None, world_birth=None,
                       world_end=None, backend="auto", return_layer_inputs=True,
                       gradient_checkpointing=None, packed=None):
        ids = token_ids if isinstance(token_ids, (tuple, list)) else self.ints(token_ids)
        x = self.embed_tokens(ids, validate=False)
        positions = self.ints(range(len(token_ids)) if packed is None else packed.self_pos)
        clocks = self.ints(birth)
        intervals = {}
        if packed is not None:
            ns = len(packed.main.self_birth)
            intervals = dict(prefix_len=ns, prefix_end=self.ints(packed.ss_prefix_end),
                             q_cu_seqlens=self.ints([0, *(ns + i for i in packed.s_offsets[1:])]),
                             k_cu_seqlens=self.ints(packed.s_offsets))
        use_ckpt = self.gradient_checkpointing if gradient_checkpointing is None else bool(gradient_checkpointing)
        use_ckpt = use_ckpt and torch.is_grad_enabled() and x.shape[0] > 0
        wc = self.ints(world_birth) if is_self and self.config.enable_sw else None
        we = self.ints(world_end) if is_self and self.config.enable_sw else None
        sw_rows = self.ints(_visible_rows(world_end)) if we is not None else None
        kvs, inputs = [], []
        for i, layer in enumerate(self.layers):
            if return_layer_inputs:
                inputs.append(x)
            if i == len(self.layers) - 1:
                with torch.autocast(device_type=self.device.type, enabled=False):
                    kvs.append(checkpoint(layer.kv, x, positions, use_reentrant=False)
                               if use_ckpt else layer.kv(x, positions))
                break
            args = (layer, x, positions, clocks, None if world_kv is None else world_kv[i],
                    wc, we, sw_rows, intervals)
            if use_ckpt:
                x, kv = checkpoint(self._content_layer, *args, is_self=is_self,
                                   backend=backend, use_reentrant=False)
            else:
                x, kv = self._content_layer(*args, is_self=is_self, backend=backend)
            kvs.append(kv)
        return tuple(kvs), tuple(inputs) if return_layer_inputs else (x,)

    def encode_world_content(self, world_token_ids, *, backend="auto", return_layer_inputs=False,
                             gradient_checkpointing=None):
        return self.content_stream(
            world_token_ids, range(len(world_token_ids)), is_self=False, backend=backend,
            return_layer_inputs=return_layer_inputs, gradient_checkpointing=gradient_checkpointing,
        )

    def g_input(self, ids, modes):
        seed = self.embed_tokens(ids, validate=False).float() + self.e_pred + self.e_mode[modes]
        return seed.to(self.config.torch_dtype)

    def _g_layer(self, layer, g, wk, wv, sk, sv, self_top_h, wc, sc, clocks,
                 delta, we, se, state0, active_rows, world_visible_rows, buckets,
                 gs, gw, mod_index, segments, *, backend):
        with torch.autocast(device_type=self.device.type, enabled=False):
            c = self.config
            if c.enable_gs:
                g = g + layer.attention(g, (sk, sv), se - 1, clocks, sc, se, path="gs",
                                        backend=backend, validate=False, active_rows=active_rows, **gs)
            g = g + layer.attention(g, (wk, wv), we - 1, clocks, wc, we, path="gw",
                                    backend=backend, validate=False, visible_rows=world_visible_rows, **gw)
            if c.enable_gdn:
                gout, state = layer.gdn(layer.input_layernorm(g), delta, state0, backend,
                                        _buckets=buckets, segments=segments)
                g = layer.add_gdn(g, gout)
            else:
                state = (g.new_zeros((c.num_attention_heads, c.head_dim, c.head_dim), dtype=torch.float32)
                         if state0 is None else state0)
            return layer.prediction_ffn(g, self.self_mod_norm, ((self_top_h, mod_index, active_rows),)), state

    def g_forward(self, prev_ids, modes, cuts, delta_tau, world_kv, self_kv,
                  world_birth, self_birth, world_end, self_end, self_top_h,
                  *, initial_gdn_states=None, backend="auto", return_layer_hiddens=False,
                  gradient_checkpointing=None, validate_non_negative=True, packed=None):
        c = self.config
        ids = prev_ids if isinstance(prev_ids, (tuple, list)) else self.ints(prev_ids)
        modes = self.ints(modes)
        g = self.g_input(ids, modes)
        wc, sc, clocks = self.ints(world_birth), self.ints(self_birth), self.ints(cuts)
        we, se, delta = self.ints(world_end), self.ints(self_end), self.ints(delta_tau)
        world_visible_rows = _visible_rows(world_end)
        visible = _visible_rows(self_end) if c.enable_gs or c.enable_self_mod else ()
        active_rows = self.ints(visible)
        gs, gw, mod_index, segments = {}, {}, se - 1, None
        if packed is not None:
            gs = dict(prefix_len=len(packed.main.self_birth), prefix_end=self.ints(packed.gs_prefix_end),
                      q_cu_seqlens=self.ints([bisect_left(visible, i) for i in packed.g_offsets]),
                      k_cu_seqlens=self.ints(packed.s_offsets))
            gw = dict(k_seq_shared=True, q_cu_seqlens=self.ints(packed.g_offsets),
                      seq_k_clock_cut=self.ints(packed.world_cuts),
                      seq_k_clock_offset=self.ints(packed.world_offsets))
            mod_index = self.ints(packed.mod_self_index)
            segments = packed.segment_offsets, packed.parents
        buckets = (distance_to_bucket_tensor(delta, validate_non_negative=validate_non_negative).long()
                   if c.enable_gdn else None)
        use_ckpt = self.gradient_checkpointing if gradient_checkpointing is None else bool(gradient_checkpointing)
        use_ckpt = use_ckpt and torch.is_grad_enabled() and g.shape[0] > 0
        states, hiddens = [], [g] if return_layer_hiddens else None
        if initial_gdn_states is not None and len(initial_gdn_states) != len(self.layers):
            raise ValueError("one initial GDN state per layer required")
        for i, layer in enumerate(self.layers):
            state0 = None if initial_gdn_states is None else initial_gdn_states[i]
            args = (layer, g, *world_kv[i], *self_kv[i], self_top_h, wc, sc, clocks, delta, we, se,
                    state0, active_rows, world_visible_rows, buckets, gs, gw, mod_index, segments)
            if use_ckpt:
                g, state = checkpoint(self._g_layer, *args, backend=backend, use_reentrant=False)
            else:
                g, state = self._g_layer(*args, backend=backend)
            states.append(state)
            if hiddens is not None:
                hiddens.append(g)
        return self.final_norm(g), tuple(states), hiddens

    def forward_sequence(self, compiled_seq, *, initial_gdn_states=None, backend="auto",
                         capture_observables=False, return_layer_hiddens=False, gradient_checkpointing=None):
        s = compiled_seq
        packed = s if isinstance(s, PackedWindow) else None
        w = packed.main if packed is not None else s
        # Explicit casting is independent of any caller's ambient autocast context.
        with torch.autocast(device_type=self.device.type, enabled=False):
            wkv, wh = self.content_stream(w.world_token_ids, w.world_birth, backend=backend,
                                          return_layer_inputs=return_layer_hiddens,
                                          gradient_checkpointing=gradient_checkpointing)
            skv, sh = self.content_stream(s.self_token_ids, s.self_birth, is_self=True, world_kv=wkv,
                                          world_birth=w.world_birth, world_end=s.self_world_end, backend=backend,
                                          return_layer_inputs=return_layer_hiddens,
                                          gradient_checkpointing=gradient_checkpointing, packed=packed)
            h, states, gh = self.g_forward(s.g_prev_id, s.mode, s.cut_clock, s.gdn_delta_tau,
                                          wkv, skv, w.world_birth, s.self_birth, s.g_world_end, s.g_self_end,
                                          sh[-1], initial_gdn_states=initial_gdn_states, backend=backend,
                                          return_layer_hiddens=return_layer_hiddens,
                                          gradient_checkpointing=gradient_checkpointing, packed=packed,
                                          validate_non_negative=packed is None)
        layers = dict(world=wh, self=sh, g=gh) if return_layer_hiddens else None
        obs = None
        if capture_observables:
            obs = dict(g_rms=h.detach().float().square().mean(-1).sqrt(),
                       gdn_state_rms=tuple(t.detach().square().mean().sqrt() for t in states if t is not None),
                       self_visible_end=self.ints(s.g_self_end).detach())
        return SequenceForwardOutput(h, states, wkv, skv, sh[-1], layers, obs)

    def forward_packed(self, layout, *, backend="auto", gradient_checkpointing=None,
                       token_chunk_size=None, capture_observables=False, calibration_rows=None):
        """Replay a known window, or return only FP32 start statistics at calibration cuts."""
        out = self.forward_sequence(layout, backend=backend, gradient_checkpointing=gradient_checkpointing,
                                    capture_observables=capture_observables)
        if calibration_rows is not None:
            return self.start_stats(out.g_hidden[calibration_rows])
        if isinstance(layout, PackedWindow):
            world, actions = layout.world, layout.actions
            wr, sr = world.rows, actions.rows
            lengths = actions.lengths
            targets = layout.target_ids
        else:
            # Cold start keeps masked steps in the recurrence, but not in CE.
            wr = [i for i, d in enumerate(layout.target_loss_domain) if d == LossDomain.WORLD_VDOC]
            sr = [i for i, d in enumerate(layout.target_loss_domain) if d == LossDomain.SELF_VSELF]
            lengths = ()
            targets = [layout.target_ids[i] for i in wr + sr]
        target_rows = wr + sr
        # Select natural exits directly from the switch statistic. Keeping that
        # projection off the World-only graph matters when lambda_act is zero.
        exits = [y == self.config.to_world_token_id for y in targets[len(wr):]]
        projection_ids = [y if y != self.config.to_world_token_id else -100 for y in targets]
        stats = self.compute_head_stats(out.g_hidden, projection_ids, target_rows=target_rows,
                                        token_chunk_size=token_chunk_size, validate=False)
        rows = self.ints(target_rows)
        doc, plain, chosen, start, leave = stats
        world_nll = doc[rows[:len(wr)]] - chosen[:len(wr)]
        self_rows = rows[len(wr):]
        if sr:
            exit_logits = leave[self_rows]
            self_targets = torch.where(torch.as_tensor(exits, device=self.device, dtype=torch.bool),
                                       exit_logits, chosen[len(wr):])
            self_nll = torch.logaddexp(plain[self_rows], exit_logits) - self_targets
            stats = doc, plain, torch.cat((chosen[:len(wr)], self_targets)), start, leave
        else:
            self_nll = doc.new_empty(0)
        logq = (-torch.segment_reduce(self_nll, "sum", lengths=self.ints(lengths), unsafe=True)
                if lengths else doc.new_empty(0))
        return PackedForwardOutput(out.g_hidden, out.world_kv, out.self_kv, out.self_top_h, stats,
                                   world_nll, self_nll, (start - doc).sigmoid(), logq, out.observables)

    def compute_head_stats(self, h, target_ids, *, chunk_size=None, compute_dtype=None, validate: bool = True,
                           target_rows=None, token_chunk_size=2048, unbiased_start=False):
        dtype = compute_dtype or self.config.torch_dtype
        cache = self._weight_cache
        legacy_compute, switch_compute = self._vocab_compute_views(dtype)
        if cache is not None:
            cache.track(self.b_to_self, self.b_to_world)
        bias = self.b_to_self.new_zeros(()) if unbiased_start else self.b_to_self
        return split_vocab_head_stats(h, self.vocab_legacy, self.vocab_switch, bias,
                                      self.b_to_world, target_ids,
                                      chunk_size or self.runtime_head_chunk_size or self.config.head_chunk_size,
                                      dtype, self.config.plain_vocab_size,
                                      legacy_compute=legacy_compute, switch_compute=switch_compute,
                                      target_rows=target_rows, token_chunk_size=token_chunk_size,
                                      track_stamps=cache is not None, validate=validate)

    def start_stats(self, h):
        """Calibration uses FP32 master projections and the unbiased start row."""
        stats = self.compute_head_stats(h, (), target_rows=(), compute_dtype=torch.float32,
                                        unbiased_start=True, validate=False)
        return stats[3], stats[0]

    def self_logits(self, h):
        dtype = self.config.torch_dtype
        legacy, switch = self._vocab_compute_views(dtype)
        plain = self.vocab_legacy if legacy is None else legacy
        exits = self.vocab_switch if switch is None else switch
        h = h.to(dtype)
        return (F.linear(h, plain[:self.config.plain_vocab_size].to(dtype)).float(),
                F.linear(h, exits[1:2].to(dtype)).float() + self.b_to_world)

    def compute_vdoc_logits(self, h):
        with torch.autocast(device_type=self.device.type, enabled=False):
            return F.linear(h.to(self.config.torch_dtype), self.vocab_legacy.to(self.config.torch_dtype)).float()
