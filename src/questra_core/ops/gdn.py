"""Differentiable delta-rule recurrence and the FLA chunk adapter.

Both backends normalize q/k externally using the same epsilon convention.
State and reference outputs use FP32; FLA output follows its input compute dtype.
"""
import importlib.util
from importlib.metadata import version, PackageNotFoundError
from itertools import accumulate

import torch
from torch.utils.checkpoint import checkpoint

FLA_SOURCE_REVISION = "39e61959e9902b0e3ac5283d8160198d02bbd11d"


def l2_norm_fp32(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().sum(dim=-1, keepdim=True) + eps)


def _fla_dtype(dtype):
    return dtype if dtype in (torch.float16, torch.bfloat16) else torch.bfloat16


def gdn_numerics_spec(backend, input_dtype):
    if backend not in ("reference", "reference_chunk", "fast"):
        raise ValueError("spec requires a resolved backend, not auto")
    dtype = str(_fla_dtype(input_dtype)).removeprefix("torch.")
    try:
        fla_version = version("fla-core") if backend == "fast" else None
    except PackageNotFoundError:
        fla_version = None
    return dict(backend=backend, initial_state="float32", final_state="float32",
                intra_chunk_state="float32", inter_chunk_snapshot=dtype if backend == "fast" else "float32",
                output=dtype if backend == "fast" else "float32",
                audited_source_revision=FLA_SOURCE_REVISION if backend == "fast" else None,
                fla_core_version=fla_version)


def _validate_seq_lengths(seq_lengths, batch_size, steps):
    message = "seq_lengths must be B integers in [0,T]"
    if not isinstance(seq_lengths, (list, tuple)) or not all(type(n) is int for n in seq_lengths):
        lengths = torch.as_tensor(seq_lengths)
        if (lengths.shape != (batch_size,) or lengths.is_floating_point() or lengths.is_complex()
                or lengths.dtype == torch.bool):
            raise ValueError(message)
        seq_lengths = lengths.tolist()
    if len(seq_lengths) != batch_size or any(n < 0 or n > steps for n in seq_lengths):
        raise ValueError(message)
    return seq_lengths


def _resolve_backend(q, backend):
    if backend not in ("auto", "reference", "reference_chunk", "fast"):
        raise ValueError("unknown GDN backend")
    if backend in ("auto", "fast"):
        if q.is_cuda and importlib.util.find_spec("fla") is not None:
            return "fast"
        if backend == "fast":
            raise RuntimeError("GDN fast backend requires CUDA + flash-linear-attention (fla)")
        return "reference"
    return backend


def _check_gdn_shapes(q, k, v, log_rho, eta, chunk_size):
    if (k.shape[:-2] != q.shape[:-2] or v.shape[:-1] != k.shape[:-1] or k.shape[-1] != q.shape[-1]
            or k.shape[-2] == 0 or q.shape[-2] % k.shape[-2] or log_rho.shape != q.shape[:-1]
            or eta.shape != q.shape[:-1] or chunk_size < 1):
        raise ValueError("incompatible GDN shapes or chunk_size")


def gdn_vectors(q, k, v):
    repeat = q.shape[-2] // k.shape[-2]
    return (l2_norm_fp32(q), l2_norm_fp32(k).repeat_interleave(repeat, dim=-2),
            v.repeat_interleave(repeat, dim=-2))


def _fla_chunk(q, k, v, g, beta, initial_state, *, chunk_size, output_final_state, cu_seqlens_cpu=None):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    cu_seqlens = None if cu_seqlens_cpu is None else cu_seqlens_cpu.to(q.device, non_blocking=True)
    return chunk_gated_delta_rule(
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(),
        g=g.contiguous(), beta=beta.float().contiguous(), scale=1.0,
        initial_state=initial_state.contiguous(), state_v_first=False, output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, use_gate_in_kernel=False,
        return_intermediate_states=False, use_graph=False, chunk_size=chunk_size,
        cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu,
    )


def gated_delta_net_recurrence(q, k, v, log_rho, eta, initial_state=None, *,
                               chunk_size=64, backend="auto", state_layout="v_first",
                               output_final_state=True, seq_lengths=None, _valid_mask=None):
    with torch.autocast(device_type=q.device.type, enabled=False):
        single = q.ndim == 3
        if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
            raise ValueError("q/k/v must be [T,H,D] or [B,T,H,D]")
        if single:
            q, k, v, log_rho, eta = (x.unsqueeze(0) for x in (q, k, v, log_rho, eta))
            if initial_state is not None:
                initial_state = initial_state.unsqueeze(0)
        b, t, hq, width = q.shape
        _check_gdn_shapes(q, k, v, log_rho, eta, chunk_size)
        if state_layout not in ("v_first", "k_first"):
            raise ValueError("state_layout must be v_first or k_first")
        backend = _resolve_backend(q, backend)
        valid = _valid_mask
        if seq_lengths is not None:
            lengths = torch.as_tensor(_validate_seq_lengths(seq_lengths, b, t),
                                      dtype=torch.long, device=q.device)
            valid = torch.arange(t, device=q.device)[None, :] < lengths[:, None]
        if valid is not None:
            q, k, v = (x.masked_fill(~valid[..., None, None], 0) for x in (q, k, v))
            log_rho, eta = (x.masked_fill(~valid[..., None], 0) for x in (log_rho, eta))
        qn, kn, ve = gdn_vectors(q, k, v)
        value_width = v.shape[-1]
        expected = (b, hq, value_width, width) if state_layout == "v_first" else (b, hq, width, value_width)
        if initial_state is not None and initial_state.shape != expected:
            raise ValueError(f"initial_state requires {expected} in {state_layout} layout")
        c = (q.new_zeros((b, hq, value_width, width), dtype=torch.float32) if initial_state is None
             else initial_state.float() if state_layout == "v_first" else initial_state.float().transpose(-1, -2))
        # The first decay multiplies a constant zero only when no initial state was supplied.
        g_eff = log_rho.float()
        if initial_state is None and t:
            g_eff = g_eff.masked_fill(torch.arange(t, device=q.device)[None, :, None] == 0, 0)
        if backend == "fast" and t:
            # FLA supports fp16/bf16; FP32 callers get one uniform BF16 compute view.
            dtype = _fla_dtype(q.dtype)
            out, final = _fla_chunk(
                qn.to(dtype), kn.to(dtype), ve.to(dtype), g_eff, eta, c.transpose(-1, -2),
                chunk_size=chunk_size, output_final_state=True)
            final = final.transpose(-1, -2)
            if valid is not None:
                out = out.masked_fill(~valid[..., None, None], 0)
                final = torch.where(valid[:, 0, None, None, None], final, c)
            c = final
        else:
            outputs = []
            stride = chunk_size if backend == "reference_chunk" else max(t, 1)
            for start in range(0, t, stride):
                for i in range(start, min(t, start + stride)):
                    old = torch.exp(g_eff[:, i, :, None, None]) * c
                    ki = kn[:, i]
                    residual = ve[:, i].float() - torch.einsum("bhvk,bhk->bhv", old, ki)
                    c = old + eta[:, i, :, None, None].float() * residual[..., None] * ki.unsqueeze(-2)
                    outputs.append(torch.einsum("bhvk,bhk->bhv", c, qn[:, i]))
            out = torch.stack(outputs, dim=1) if outputs else qn.new_empty((b, 0, hq, value_width))
        final = c if state_layout == "v_first" else c.transpose(-1, -2)
        if single:
            out, final = out.squeeze(0), final.squeeze(0)
        return out, final if output_final_state else None


def independent_gdn(q, k, v, log_rho, eta, initial, cu_cpu, *, backend, output_final_state):
    """Packed independent continuations seeded with FP32 V-first pool states."""
    if backend == "fast":
        dtype = _fla_dtype(q.dtype)
        vectors = [x.to(dtype).unsqueeze(0) for x in gdn_vectors(q, k, v)]
        out, final = _fla_chunk(*vectors, log_rho.unsqueeze(0), eta.unsqueeze(0),
                                initial.transpose(-1, -2), chunk_size=64,
                                output_final_state=output_final_state, cu_seqlens_cpu=cu_cpu)
        return out.squeeze(0), final.transpose(-1, -2) if final is not None else None
    offsets = cu_cpu.tolist()
    outputs, states = [], []
    for idx, (a, b) in enumerate(zip(offsets, offsets[1:])):
        out, final = gated_delta_net_recurrence(q[a:b], k[a:b], v[a:b], log_rho[a:b], eta[a:b],
                                                initial[idx], backend=backend, output_final_state=output_final_state)
        outputs.append(out)
        if output_final_state:
            states.append(final)
    return torch.cat(outputs), torch.stack(states) if states else None


def _segmented_reference(vectors, offsets, parents, junctions, *, backend, chunk_size):
    states = {}
    outputs = []
    needs_grad = torch.is_grad_enabled() and any(x.requires_grad for x in vectors)
    for start, stop, parent in zip(offsets, offsets[1:], parents):
        state = states.get(parent)
        for begin in range(start, stop, chunk_size):
            end = min(begin + chunk_size, stop)
            args = tuple(x[begin:end] for x in vectors)
            kwargs = dict(initial_state=state, backend=backend, chunk_size=chunk_size,
                          output_final_state=end < stop or stop - 1 in junctions)
            if needs_grad:
                out, state = checkpoint(gated_delta_net_recurrence, *args, **kwargs,
                                        use_reentrant=False, preserve_rng_state=False)
            else:
                out, state = gated_delta_net_recurrence(*args, **kwargs)
            outputs.append(out)
        if stop - 1 in junctions:
            states[stop - 1] = state
    return outputs


def _segmented_fast(q, k, v, log_rho, eta, offsets, parents, junctions, *, chunk_size):
    dtype = _fla_dtype(q.dtype)
    vectors = tuple(x.to(dtype) for x in gdn_vectors(q, k, v))
    roots = q.new_tensor([start for start, parent in zip(offsets, parents) if parent == -1],
                         dtype=torch.long)
    vectors += (log_rho.float().index_fill(0, roots, 0), eta.float())
    # FLA's K-first FP32 state stays in that layout across calls.
    zero = q.new_zeros((q.shape[-2], q.shape[-1], v.shape[-1]), dtype=torch.float32)
    states = {-1: zero}
    outputs = [None] * len(parents)

    def scan(indices, keep_state):
        if not indices:
            return
        spans = [(offsets[i], offsets[i + 1]) for i in indices]
        lengths = [end - start for start, end in spans]
        if indices[-1] - indices[0] + 1 == len(indices):
            packed = tuple(x[spans[0][0]:spans[-1][1]].unsqueeze(0) for x in vectors)
        else:
            packed = tuple(torch.cat([x[a:b] for a, b in spans]).unsqueeze(0) for x in vectors)
        seeds = [states[parents[i]] for i in indices]
        initial = seeds[0].unsqueeze(0) if len(indices) == 1 else torch.stack(seeds)
        cu = None
        if len(indices) > 1:
            cu = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.long, device="cpu")
        out, final = _fla_chunk(*packed, initial, chunk_size=chunk_size,
                                output_final_state=keep_state, cu_seqlens_cpu=cu)
        for i, piece in zip(indices, out.squeeze(0).split(lengths)):
            outputs[i] = piece
        if keep_state:
            for i, state in zip(indices, final.unbind()):
                states[offsets[i + 1] - 1] = state

    # Main-chain ancestors must run in order. Junctions with only leaf children
    # can share one launch once those ancestors are ready.
    ancestors = {parent for stop, parent in zip(offsets[1:], parents) if stop - 1 in junctions}
    last_junctions, leaves = [], []
    for i, stop in enumerate(offsets[1:]):
        if stop - 1 in ancestors:
            scan([i], keep_state=True)
        elif stop - 1 in junctions:
            last_junctions.append(i)
        else:
            leaves.append(i)
    scan(last_junctions, keep_state=True)
    scan(leaves, keep_state=False)
    return outputs


def segmented_gdn(q, k, v, log_rho, eta, offsets, parents, *, backend="auto", chunk_size=64):
    """Scan packed [T,H,D] projections and return the output in packed row order.

    Nonempty segments run from offsets[i] to offsets[i+1] (exclusive).
    parents[i] is the final row of an earlier segment, or -1 for a root.
    q/k are normalized here. log_rho and eta already contain the decay and write gates.
    """
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("segmented q/k/v must be [T,H,D]")
    _check_gdn_shapes(q, k, v, log_rho, eta, chunk_size)
    if (len(offsets) != len(parents) + 1 or offsets[0] != 0 or offsets[-1] != q.shape[0]
            or any(start >= stop for start, stop in zip(offsets, offsets[1:]))):
        raise ValueError("offsets must partition the packed G rows into nonempty segments")
    ends = {stop - 1 for stop in offsets[1:]}
    if any(parent != -1 and (parent not in ends or parent >= start)
           for start, parent in zip(offsets, parents)):
        raise ValueError("each parent must be -1 or the last row of an earlier segment")
    backend = _resolve_backend(q, backend)
    if not parents:
        dtype = _fla_dtype(q.dtype) if backend == "fast" else torch.float32
        return q.new_empty((0, q.shape[1], v.shape[-1]), dtype=dtype)

    junctions = set(parents) - {-1}
    if backend == "fast":
        with torch.autocast(device_type=q.device.type, enabled=False):
            outputs = _segmented_fast(q, k, v, log_rho, eta, offsets, parents, junctions,
                                      chunk_size=chunk_size)
    else:
        outputs = _segmented_reference((q, k, v, log_rho, eta), offsets, parents, junctions,
                                       backend=backend, chunk_size=chunk_size)
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
