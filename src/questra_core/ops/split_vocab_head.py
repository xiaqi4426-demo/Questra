"""Tied vocabulary projection with token- and vocabulary-tiled statistics and VJP."""
from collections import defaultdict
from operator import index

import torch


def _stamp(p):
    return p._version, p.data_ptr(), p.device, p.dtype


def _check_stamps(stamps):
    for p, stamp in stamps:
        if _stamp(p) != stamp:
            raise RuntimeError("parameter changed during step_weight_cache")


def _target_plan(ids, rows, n, vocab, token_chunk, vocab_chunk, device, validate):
    """Index the targets by logit tile once. IDs and rows may already be host metadata."""
    def integers(seq):
        if isinstance(seq, torch.Tensor):
            if seq.ndim != 1 or seq.dtype != torch.int64:
                raise ValueError("expected a one-dimensional int64 target vector")
            return seq.tolist()
        return seq

    ids = integers(ids)
    rows = range(n) if rows is None else integers(rows)
    if len(rows) != len(ids):
        raise ValueError("target_ids must have one entry per target row")
    tiles = defaultdict(list)
    switches = [[], []]
    for pos, (row, token) in enumerate(zip(rows, ids)):
        row, token = index(row), index(token)
        if validate and not (0 <= row < n):
            raise ValueError("target row outside hidden states")
        if token == -100:
            continue
        if 0 <= token < vocab:
            tile = row // token_chunk, token // vocab_chunk
            tiles[tile].append((pos, row % token_chunk, token % vocab_chunk))
        elif token in (vocab, vocab + 1):
            switches[token - vocab].append((pos, row))
        else:
            raise ValueError("target outside legacy/switch vocabulary (reserved IDs are forbidden)")

    # Transfer packed indices once, then take views for each occupied tile.
    packed = torch.tensor([entry for group in tiles.values() for entry in group],
                          dtype=torch.long, device=device).reshape(-1, 3)
    offset = 0
    groups = {}
    for tile, entries in tiles.items():
        end = offset + len(entries)
        groups[tile] = packed[offset:end].unbind(1)
        offset = end
    return len(ids), groups, switches


class _LegacyStats(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, master, compute, hc_all, plain, token_chunk, vocab_chunk,
                target_count, target_tiles, track):
        n, vocab = h.shape[0], master.shape[0]
        dtype = hc_all.dtype
        ap = h.new_full((n,), -torch.inf, dtype=torch.float32)
        ar = torch.full_like(ap, -torch.inf)
        targets = ap.new_zeros(target_count)
        for i in range(0, n, token_chunk):
            rows = slice(i, i + token_chunk)
            hc = hc_all[rows]
            for j in range(0, vocab, vocab_chunk):
                cols = slice(j, j + vocab_chunk)
                ec = master[cols].to(dtype) if compute is None else compute[cols]
                z = (hc @ ec.T).float()
                p = min(max(plain - j, 0), len(ec))
                if p:
                    ap[rows] = torch.logaddexp(ap[rows], z[:, :p].logsumexp(-1))
                if p < len(ec):
                    ar[rows] = torch.logaddexp(ar[rows], z[:, p:].logsumexp(-1))
                target = target_tiles.get((i // token_chunk, j // vocab_chunk))
                if target is not None:
                    pos, r, c = target
                    targets[pos] = z[r, c]
        ad = torch.logaddexp(ap, ar)
        ctx.save_for_backward(hc_all, master, compute, ad, ap)
        ctx.dims = plain, token_chunk, vocab_chunk
        ctx.target_tiles = target_tiles
        ctx.stamps = ((master, _stamp(master)),) if track else ()
        ctx.set_materialize_grads(False)
        return ad, ap, targets

    @staticmethod
    def backward(ctx, gd, gp, gy):
        _check_stamps(ctx.stamps)
        hc_all, master, compute, ad, ap = ctx.saved_tensors
        plain, token_chunk, vocab_chunk = ctx.dims
        dtype = hc_all.dtype
        acc = torch.float64 if dtype == torch.float64 else torch.float32
        dh = torch.zeros_like(hc_all, dtype=acc) if ctx.needs_input_grad[0] else None
        de = torch.zeros_like(master, dtype=acc) if ctx.needs_input_grad[1] else None
        with torch.autocast(hc_all.device.type, enabled=False):
            for i in range(0, len(hc_all), token_chunk):
                rows = slice(i, i + token_chunk)
                hc = hc_all[rows]
                hf = hc.to(acc)
                for j in range(0, len(master), vocab_chunk):
                    cols = slice(j, j + vocab_chunk)
                    target = ctx.target_tiles.get((i // token_chunk, j // vocab_chunk))
                    if gd is None and (gp is None or j >= plain) and (gy is None or target is None):
                        continue
                    ec = master[cols].to(dtype) if compute is None else compute[cols]
                    z = (hc @ ec.T).float()
                    delta = (gd[rows, None] * (z - ad[rows, None]).exp()
                             if gd is not None else torch.zeros_like(z))
                    p = min(max(plain - j, 0), len(ec))
                    if gp is not None and p:
                        delta[:, :p] += gp[rows, None] * (z[:, :p] - ap[rows, None]).exp()
                    if gy is not None and target is not None:
                        pos, r, c = target
                        delta.index_put_((r, c), gy[pos], accumulate=True)
                    delta = delta.to(acc)
                    if dh is not None:
                        # Reduce each vocabulary tile from zero before adding its partial dH.
                        dh[rows].add_(delta @ ec.to(acc))
                    if de is not None:
                        de[cols].addmm_(delta.T, hf)
        return dh, None if de is None else de.to(master.dtype), *(None,) * 8


class _SwitchProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, master, compute, hc_all, token_chunk, track):
        es = master.to(hc_all.dtype) if compute is None else compute
        a = h.new_empty(len(h), dtype=torch.float32)
        b = torch.empty_like(a)
        for i in range(0, len(h), token_chunk):
            rows = slice(i, i + token_chunk)
            hc = hc_all[rows]
            a[rows] = (hc @ es[0]).float()
            b[rows] = (hc @ es[1]).float()
        ctx.save_for_backward(hc_all, es)
        ctx.token_chunk, ctx.master_dtype = token_chunk, master.dtype
        ctx.stamps = ((master, _stamp(master)),) if track else ()
        ctx.set_materialize_grads(False)
        return a, b

    @staticmethod
    def backward(ctx, ga, gb):
        _check_stamps(ctx.stamps)
        hc_all, es = ctx.saved_tensors
        acc = torch.float64 if es.dtype == torch.float64 else torch.float32
        dh = torch.empty_like(hc_all, dtype=acc) if ctx.needs_input_grad[0] else None
        de = torch.zeros_like(es, dtype=acc) if ctx.needs_input_grad[1] else None
        with torch.autocast(hc_all.device.type, enabled=False):
            for i in range(0, len(hc_all), ctx.token_chunk):
                rows = slice(i, i + ctx.token_chunk)
                ds = torch.stack((ga[rows] if ga is not None else torch.zeros_like(gb[rows]),
                                  gb[rows] if gb is not None else torch.zeros_like(ga[rows])), dim=1).to(acc)
                if dh is not None:
                    dh[rows] = ds @ es.to(acc)
                if de is not None:
                    de.addmm_(ds.T, hc_all[rows].to(acc))
        return dh, None if de is None else de.to(ctx.master_dtype), None, None, None, None


def split_vocab_head_stats(h, E_legacy, E_switch, b_to_self, b_to_world, target_ids,
                           chunk_size=16384, compute_dtype=None, plain_vocab_size=151643,
                           *, legacy_compute=None, switch_compute=None, direct_grad_accum=False,
                           track_stamps=False, validate=True, target_rows=None, token_chunk_size=2048):
    """Return (doc logZ, plain logZ, target logits, start logits, exit logits).

    target_rows maps each requested target to a hidden row. Only the third output
    follows target order. direct_grad_accum is accepted for older cache callers.
    """
    token_chunk_size = 2048 if token_chunk_size is None else token_chunk_size
    if h.ndim != 2 or E_legacy.ndim != 2 or E_switch.shape != (2, h.shape[1]):
        raise ValueError("expected h[N,D], E_legacy[V,D], E_switch[2,D]")
    if (E_legacy.shape[1] != h.shape[1] or not 1 <= plain_vocab_size <= len(E_legacy)
            or chunk_size < 1 or token_chunk_size < 1):
        raise ValueError("invalid vocabulary, projection width or chunk_size")
    if b_to_self.numel() != 1 or b_to_world.numel() != 1:
        raise ValueError("switch biases must be scalar tensors")
    size, tiles, switches = _target_plan(target_ids, target_rows, len(h), len(E_legacy),
                                         token_chunk_size, chunk_size, h.device, validate)
    grad = torch.is_grad_enabled() and any(p.requires_grad for p in (h, E_legacy, E_switch, b_to_self, b_to_world))
    if not len(h):
        empty = h.reshape(-1)[:0].float()
        if grad and not empty.requires_grad:
            empty.requires_grad_()
        return (empty,) * 5
    dtype = compute_dtype or h.dtype
    # Accumulate adjoints of the two projections before rounding back to h.dtype.
    with torch.autocast(h.device.type, enabled=False):
        hc = h.detach().to(dtype)
        ha = (h.float() if h.dtype in (torch.float16, torch.bfloat16)
              and h.requires_grad and torch.is_grad_enabled() else h)
        ad, ap, y = _LegacyStats.apply(ha, E_legacy, legacy_compute, hc, plain_vocab_size,
                                       token_chunk_size, chunk_size, size, tiles,
                                       track_stamps or legacy_compute is not None)
        a, b = _SwitchProjection.apply(ha, E_switch, switch_compute, hc, token_chunk_size,
                                      track_stamps or switch_compute is not None)
        a = a + b_to_self.float().reshape(())
        b = b + b_to_world.float().reshape(())
        if not tiles:
            y = ad.new_zeros(size, requires_grad=grad and not any(switches))
        for entries, logits in zip(switches, (a, b)):
            if entries:
                pos, rows = torch.tensor(entries, dtype=torch.long, device=h.device).unbind(1)
                y = y.index_copy(0, pos, logits[rows])
    return ad, ap, y, a, b


class SplitVocabHeadStats:
    """Compatibility entry point for callers using SplitVocabHeadStats.apply(...)."""
    apply = staticmethod(split_vocab_head_stats)


def _prepare_mask(ref, mask):
    mask = torch.as_tensor(mask, device=ref.device, dtype=torch.bool)
    if mask.shape != ref.shape:
        raise ValueError(f"supervision mask shape {tuple(mask.shape)} does not match stats shape {tuple(ref.shape)}")
    return mask


def _masked_sum(values, mask):
    if mask is None:
        return values.sum(), values.numel()
    mask = _prepare_mask(values, mask)
    count = mask.sum()
    if not bool(mask.any()):
        return values.new_zeros((), requires_grad=values.requires_grad and torch.is_grad_enabled()), count
    return values[mask].sum(), count


def world_vdoc_nll(stats, mask=None):
    return _masked_sum(stats[0] - stats[2], mask)


def self_vself_nll(stats, mask=None):
    if mask is not None:
        mask = _prepare_mask(stats[0], mask)
        if not bool(mask.any()):
            return stats[0].new_zeros((), requires_grad=torch.is_grad_enabled() and any(s.requires_grad for s in stats)), mask.sum()
    return _masked_sum(torch.logaddexp(stats[1], stats[4]) - stats[2], mask)


def start_prob_from_stats(stats):
    return torch.sigmoid(stats[3] - stats[0])
