"""Event-biased attention over a shared prefix and sequence-local tail."""
from bisect import bisect_left
import importlib.util
import math
import torch

from ..buckets import NUM_BUCKETS, distance_to_bucket_tensor


def _sequence_ranges(cu, total):
    if cu is None:
        return [0, total]
    values = cu.tolist()
    if len(values) < 2 or values[0] != 0 or values[-1] != total or any(a > b for a, b in zip(values, values[1:])):
        raise ValueError("cu_seqlens must span the packed input monotonically")
    return values


def _validate_metadata(q, k, v, qc, kc, end, bias, qcu, kcu,
              pk, pv, pc, pe, shared, offsets, cuts):
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.shape[2] != k.shape[2]:
        raise ValueError("expected q[Nq,Hq,D], k/v[Nk,Hkv,D]")
    if not all(q.shape[1:]) or k.shape[1] == 0 or q.shape[1] % k.shape[1]:
        raise ValueError("Hq must be divisible by Hkv and head width must be positive")
    if any(x is not None for x in (pk, pv, pc, pe)):
        if (any(x is None for x in (pk, pv, pc, pe)) or pk.ndim != 3
                or pk.shape[1:] != k.shape[1:] or pv.shape != pk.shape
                or pc.shape != (pk.shape[0],) or pe.shape != qc.shape):
            raise ValueError("prefix k/v, clock and visible_end must describe one shared prefix")
    if not q.is_floating_point() or any(x is not None and x.dtype != q.dtype for x in (k, v, pk, pv)):
        raise ValueError("q/k/v require one floating compute dtype")
    if qc.shape != (q.shape[0],) or kc.shape != (k.shape[0],) or end.shape != qc.shape:
        raise ValueError("clocks and visible_end must match token counts")
    if any(x is not None and (x.ndim != 1 or x.dtype not in (torch.int32, torch.int64))
           for x in (qc, kc, end, pc, pe, qcu, kcu, offsets, cuts)):
        raise ValueError("clocks, visible_end and sequence metadata require integer vectors")
    if any(x is not None and x.device != q.device
           for x in (k, v, qc, kc, end, bias, qcu, kcu, pk, pv, pc, pe, offsets, cuts)):
        raise ValueError("all attention inputs must share a device")
    if bias is not None and bias.shape != (q.shape[1], NUM_BUCKETS):
        raise ValueError("bias table must be [Hq,60]")

    if shared:
        if kcu is not None or qcu is None or offsets is None or offsets.shape != (qcu.numel() - 1,):
            raise ValueError("shared tail requires q_cu_seqlens and one clock offset per sequence")
        if cuts is not None and cuts.shape != offsets.shape:
            raise ValueError("shared keys require one clock cut per sequence")
    else:
        if offsets is not None or cuts is not None or (qcu is None) != (kcu is None):
            raise ValueError("packed private tails need both q/k cu_seqlens and no clock offsets")
        if qcu is not None and qcu.numel() != kcu.numel():
            raise ValueError("q/k packed sequence counts differ")


def _ranges(qcu, kcu, nq, nk, shared):
    qr = _sequence_ranges(qcu, nq)
    if shared:
        tails = [(0, nk)] * (len(qr) - 1)
    else:
        kr = _sequence_ranges(kcu, nk)
        tails = list(zip(kr, kr[1:]))
    return qr, tails


def _sequence_clocks(clocks, seq, offsets, cuts):
    clocks = clocks.long()
    if offsets is None:
        return clocks
    shift = offsets[seq].long()
    if cuts is not None:
        shift = torch.where(torch.arange(clocks.numel(), device=clocks.device) >= cuts[seq], shift, 0)
    return clocks + shift


def _validate(q, k, v, qc, kc, end, bias, qcu, kcu,
              pk, pv, pc, pe, shared, offsets, cuts):
    qr, tails = _ranges(qcu, kcu, q.shape[0], k.shape[0], shared)

    # Prefix maxima check every visible pair, even if keys' birth clocks are unordered.
    qc, kc = qc.long(), kc.long()
    bad_clocks = (qc < 0).any() | (kc < 0).any()
    bad_end, bad_distance = bad_clocks.new_zeros(()), bad_clocks.new_zeros(())

    def check_interval(clocks, ends, maxima):
        outside = ((ends < 0) | (ends > maxima.numel())).any()
        if not maxima.numel():
            return outside, outside.new_zeros(())
        last = (ends.long() - 1).clamp(0, maxima.numel() - 1)
        return outside, ((ends > 0) & (clocks < maxima[last])).any()

    if pk is not None:
        pc = pc.long()
        bad_clocks = bad_clocks | (pc < 0).any()
        bad_end, bad_distance = check_interval(qc, pe, pc.cummax(0).values)
    if cuts is not None and ((cuts < 0) | (cuts > kc.numel())).any():
        raise ValueError("clock cut outside shared key range")
    for seq, (a, b, (c, d)) in enumerate(zip(qr, qr[1:], tails)):
        clocks = _sequence_clocks(kc[c:d], seq, offsets, cuts)
        if shared:
            bad_clocks = bad_clocks | (clocks < 0).any()
        maxima = clocks.cummax(0).values
        outside, negative = check_interval(qc[a:b], end[a:b], maxima)
        bad_end = bad_end | outside
        bad_distance = bad_distance | negative
    invalid_clock, invalid_end, invalid_distance = torch.stack((bad_clocks, bad_end, bad_distance)).tolist()
    if invalid_clock:
        raise ValueError("effective event clocks must be nonnegative and fit int64")
    if invalid_end:
        raise ValueError("visible_end outside sequence key range")
    if invalid_distance:
        raise ValueError("negative event distance at a visible query/key pair")
    return qr, tails


def _reference_value_mix(prob, vals):
    if vals.dtype == torch.float32 or not vals.requires_grad:
        return torch.einsum("hgqk,khd->qhgd", prob, vals.float())
    # Preserve the FP32 output and probability gradient. Only the shared
    # value gradient needs the wider accumulator across CPU query groups.
    mixed = torch.einsum("hgqk,khd->qhgd", prob, vals.float().detach())
    value_vjp = torch.einsum("hgqk,khd->qhgd", prob.detach().double(), vals)
    return mixed + (value_vjp - value_vjp.detach()).float()


def _reference_matmul(lhs, rhs, key_count):
    # Self insertions can add queries without adding World keys. Keep each
    # GEMM within the query width of the square causal reference.
    if lhs.shape[1] <= key_count:
        return torch.matmul(lhs, rhs)
    return torch.cat([torch.matmul(block, rhs) for block in lhs.split(key_count, dim=1)], dim=1)


def _reference(q, k, v, qc, kc, end, bias, scale, qr, tails, pk, pv, pc, pe, offsets, cuts, visible_rows):
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf, kf = q.float(), k.float()
        train_values = torch.is_grad_enabled() and (v.requires_grad or (pv is not None and pv.requires_grad))
        value_dtype = (torch.float64 if v.device.type == "cpu" and v.dtype == torch.float32 and train_values
                       else torch.float32)
        vf = v.to(value_dtype)
        # Keep empty calls differentiable without reading any invisible values.
        out = torch.zeros_like(qf) + qf[:0].sum() + kf[:0].sum() + vf[:0].sum().float()
        if pk is not None:
            pk, pv = pk.float(), pv.to(value_dtype)
            out = out + pk[:0].sum() + pv[:0].sum().float()
        bf = None if bias is None else bias.float()
        if bf is not None:
            out = out + bf[:0].sum()
        repeat = q.shape[1] // k.shape[1]
        known_rows = None if visible_rows is None else torch.as_tensor(
            visible_rows, dtype=torch.long, device=q.device)
        for seq, (a, b, (c, d)) in enumerate(zip(qr, qr[1:], tails)):
            if known_rows is None:
                active = end[a:b] > 0
                if pe is not None:
                    active = active | (pe[a:b] > 0)
                rows = active.nonzero(as_tuple=True)[0] + a
            else:
                rows = known_rows[bisect_left(visible_rows, a):bisect_left(visible_rows, b)]
            if not rows.numel():
                continue
            query = qf[rows]
            if train_values:
                query = query.unflatten(1, (k.shape[1], repeat))
            else:
                # Match Qwen3's per-head GEMM shape for reference evaluation.
                query = query.transpose(0, 1)
            scores, values = [], []
            segments = [(kf[c:d], vf[c:d], _sequence_clocks(kc[c:d], seq, offsets, cuts), end)]
            if pk is not None:
                segments.insert(0, (pk, pv, pc.long(), pe))
            key_count = sum(keys.shape[0] for keys, _, _, _ in segments)
            for keys, vals, clocks, ends in segments:
                if not keys.shape[0]:
                    continue
                if train_values:
                    score = torch.einsum("qhgd,khd->hgqk", query, keys).flatten(0, 1) * scale
                else:
                    keys_h = keys.repeat_interleave(repeat, dim=1).transpose(0, 1)
                    score = _reference_matmul(query, keys_h.transpose(-1, -2), key_count) * scale
                visible = torch.arange(keys.shape[0], device=q.device)[None, :] < ends[rows, None]
                if bf is not None:
                    distance = qc[rows, None].long() - clocks[None, :]
                    buckets = distance_to_bucket_tensor(torch.where(visible, distance, 0), validate_non_negative=False)
                    score = score + bf[:, buckets.long()]
                scores.append(score.masked_fill(~visible, -torch.inf))
                values.append(vals)
            probs = torch.softmax(torch.cat(scores, dim=-1) if len(scores) > 1 else scores[0], dim=-1)
            prob_segments = probs.split([vals.shape[0] for vals in values], dim=-1)
            if train_values:
                parts = (_reference_value_mix(prob.unflatten(0, (k.shape[1], repeat)), vals).flatten(1, 2)
                         for prob, vals in zip(prob_segments, values))
            else:
                parts = (_reference_matmul(prob, vals.repeat_interleave(repeat, dim=1).transpose(0, 1),
                                           key_count).transpose(0, 1)
                         for prob, vals in zip(prob_segments, values))
            result = next(parts)
            for part in parts:
                result = result + part
            out = out.index_copy(0, rows, result.float())
        return out.to(q.dtype)


def event_bias_attention(q, k, v, q_clock, k_clock, visible_end, bias_table, *,
                         sm_scale=None, backend="auto", causal_ww=False, full_causal_ww=False,
                         q_cu_seqlens=None, k_cu_seqlens=None, prefix_k=None, prefix_v=None,
                         prefix_k_clock=None, prefix_visible_end=None, k_seq_shared=False,
                         seq_k_clock_offset=None, seq_k_clock_cut=None, validate: bool = True, visible_rows=None):
    """Shared W ends are absolute. Keys at or after each cut use that sequence's offset.

    Omitting cuts shifts all shared keys. Private ends are local to the sequence.
    full_causal_ww marks a compiled, square WW prefill with ends 1..N.
    """
    # Trusted CPU metadata lists the sorted queries that see either interval.
    # visible_end stays authoritative for causal_ww, including rectangular queries.
    _validate_metadata(
        q, k, v, q_clock, k_clock, visible_end, bias_table, q_cu_seqlens, k_cu_seqlens,
        prefix_k, prefix_v, prefix_k_clock, prefix_visible_end, k_seq_shared, seq_k_clock_offset, seq_k_clock_cut,
    )
    if validate:
        qr, tails = _validate(
            q, k, v, q_clock, k_clock, visible_end, bias_table, q_cu_seqlens, k_cu_seqlens,
            prefix_k, prefix_v, prefix_k_clock, prefix_visible_end, k_seq_shared, seq_k_clock_offset, seq_k_clock_cut,
        )
    scale = 1 / math.sqrt(q.shape[-1]) if sm_scale is None else sm_scale
    if backend not in ("auto", "reference", "fast"):
        raise ValueError("unknown attention backend")
    fast = q.is_cuda and importlib.util.find_spec("triton") is not None
    if (q.is_cuda and (backend == "auto" or backend == "fast" and fast) and causal_ww and bias_table is None
            and prefix_k is None and q_cu_seqlens is None and 0 < q.shape[0] == k.shape[0]
            and q.dtype in (torch.float16, torch.bfloat16)):
        # Existing callers may provide arbitrary square or rectangular visibility.
        # Only the compiled prefill supplies the host-side full-causal guarantee.
        full = full_causal_ww
        if validate:
            full = torch.equal(visible_end, torch.arange(1, len(q) + 1, device=q.device, dtype=visible_end.dtype))
        if full:
            inputs = tuple(x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
            grouped = q.shape[1] != k.shape[1]
            params = torch.backends.cuda.SDPAParams(*inputs, None, 0., True, grouped)
            if torch.backends.cuda.can_use_flash_attention(params):
                from torch.nn.attention import SDPBackend, sdpa_kernel
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast(q.device.type, enabled=False):
                    out = torch.nn.functional.scaled_dot_product_attention(
                        *inputs, is_causal=True, scale=scale, enable_gqa=grouped)
                return out.squeeze(0).transpose(0, 1)
    if backend == "auto":
        backend = "fast" if fast else "reference"
    if backend == "fast":
        if not fast:
            raise RuntimeError("event attention fast backend requires CUDA + triton")
        from .event_bias_attn_triton import triton_event_bias_attention

        return triton_event_bias_attention(
            q, k, v, q_clock, k_clock, visible_end, None, bias_table, scale,
            q_cu_seqlens=q_cu_seqlens, k_cu_seqlens=k_cu_seqlens,
            prefix_k=prefix_k, prefix_v=prefix_v, prefix_k_clock=prefix_k_clock,
            prefix_visible_end=prefix_visible_end, k_seq_shared=k_seq_shared,
            seq_k_clock_offset=seq_k_clock_offset, seq_k_clock_cut=seq_k_clock_cut, visible_rows=visible_rows,
        )
    if not validate:
        qr, tails = _ranges(q_cu_seqlens, k_cu_seqlens, q.shape[0], k.shape[0], k_seq_shared)
    return _reference(q, k, v, q_clock, k_clock, visible_end, bias_table, scale, qr, tails,
                      prefix_k, prefix_v, prefix_k_clock, prefix_visible_end,
                      seq_k_clock_offset, seq_k_clock_cut, visible_rows)
