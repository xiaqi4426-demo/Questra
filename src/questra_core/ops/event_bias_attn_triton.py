"""Dual-interval event attention over Q/K tiles.

A Q tile owns its online softmax and bias partial. A KV tile owns its
gradient across every visible query and grouped head.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

LOG2E = 1.4426950408889634
NUM_BUCKETS = 60
BUCKET_C1 = 1.1892071962356567
BUCKET_C2 = 1.4142136573791504
BUCKET_C3 = 1.6817928552627563
SATURATION_DISTANCE = 55109

if triton is not None:
    @triton.jit
    def _distance_bucket(distance):
        distance = tl.minimum(distance, 55109).to(tl.int32)
        bits = distance.to(tl.float32).to(tl.int32, bitcast=True)
        exponent = (bits >> 23) - 127
        mantissa = ((bits & 0x7FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
        sub = ((mantissa >= 1.1892071962356567).to(tl.int32)
               + (mantissa >= 1.4142136573791504).to(tl.int32)
               + (mantissa >= 1.6817928552627563).to(tl.int32))
        return tl.where(distance < 8, distance, tl.minimum(8 + 4 * (exponent - 3) + sub, 59))

    @triton.jit
    def _query_meta(Meta, rows, NQ):
        clock = tl.load(Meta + rows * 7, rows < NQ, 0)
        end = tl.load(Meta + rows * 7 + 1, rows < NQ, 0).to(tl.int32)
        start = tl.load(Meta + rows * 7 + 2, rows < NQ, 0).to(tl.int32)
        seq = tl.load(Meta + rows * 7 + 3, rows < NQ, 0).to(tl.int32)
        prefix_end = tl.load(Meta + rows * 7 + 4, rows < NQ, 0).to(tl.int32)
        offset = tl.load(Meta + rows * 7 + 5, rows < NQ, 0)
        cut = tl.load(Meta + rows * 7 + 6, rows < NQ, 0).to(tl.int32)
        return clock, end, start, seq, prefix_end, offset, cut

    @triton.jit
    def _query_rows(Tiles, tile, NQ, BQ: tl.constexpr):
        start = tl.load(Tiles + tile * 4)
        stop = tl.load(Tiles + tile * 4 + 1)
        rows = start + tl.arange(0, BQ)
        return tl.where(rows < stop, rows, NQ)

    @triton.jit
    def _load_tile(X, rows, dims, n, head, H: tl.constexpr, D: tl.constexpr):
        ptr = X + (rows[:, None].to(tl.int64) * H + head) * D + dims[None, :]
        return tl.load(ptr, (rows[:, None] < n) & (dims[None, :] < D), 0)

    @triton.jit
    def _store_tile(X, values, rows, dims, n, head, H: tl.constexpr, D: tl.constexpr):
        ptr = X + (rows[:, None].to(tl.int64) * H + head) * D + dims[None, :]
        tl.store(ptr, values, (rows[:, None] < n) & (dims[None, :] < D))

    @triton.jit
    def _key_range(interval: tl.constexpr, end, start, prefix_end, BK: tl.constexpr):
        if interval == 0:
            return 0, tl.max(prefix_end, 0)
        lo = tl.min(tl.where(end > 0, start, 2147483647), 0)
        hi = tl.max(tl.where(end > 0, start + end, 0), 0)
        return tl.where(hi > 0, lo // BK * BK, 0), hi

    @triton.jit
    def _scores(query, key, cols, key_count, KClock, KSeq, Bias, head,
                q_clock, end, start, q_seq, prefix_end, offset, cut,
                IS_PREFIX: tl.constexpr, SHARED: tl.constexpr,
                SCALE: tl.constexpr, HAS_BIAS: tl.constexpr):
        if IS_PREFIX:
            visible = cols[None, :] < prefix_end[:, None]
        elif SHARED:
            visible = cols[None, :] < end[:, None]
        else:
            k_seq = tl.load(KSeq + cols, cols < key_count, -1)
            local = cols[None, :] - start[:, None]
            visible = (q_seq[:, None] == k_seq[None, :]) & (local >= 0) & (local < end[:, None])
        visible &= cols[None, :] < key_count
        score = tl.dot(query, tl.trans(key), input_precision="ieee") * SCALE
        if HAS_BIAS:
            k_clock = tl.load(KClock + cols, cols < key_count, 0).to(tl.int64)
            if not IS_PREFIX and SHARED:
                shift = tl.where(cols[None, :] >= cut[:, None], offset[:, None], 0)
                distance = q_clock[:, None] - (k_clock[None, :] + shift)
            else:
                distance = q_clock[:, None] - k_clock[None, :]
            bucket = _distance_bucket(tl.where(visible, distance, 0))
            score += tl.load(Bias + head * 60 + bucket).to(tl.float32)
        else:
            bucket = tl.full(visible.shape, 0, tl.int32)
        return tl.where(visible, score * 1.4426950408889634, -float("inf")), bucket, visible

    @triton.jit
    def _weighted_dot(weight, value, acc):
        # A single BF16 rounding of the probabilities can move BF16 outputs by
        # more than one ULP. Split off the residual while retaining tensor cores.
        if value.dtype == tl.float32:
            return tl.dot(weight, value, acc, input_precision="ieee")
        high = weight.to(value.dtype)
        accum = tl.dot(high, value, acc, input_precision="ieee")
        low = (weight - high.to(tl.float32)).to(value.dtype)
        return tl.dot(low, value, accum, input_precision="ieee")

    @triton.jit
    def _forward(Q, K, V, PK, PV, Meta, KC, PC, KSeq, Tiles, Active, Bias, O, LSE, NQ, NK, NP,
                 H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, SCALE: tl.constexpr,
                 HAS_BIAS: tl.constexpr, SHARED: tl.constexpr, HAS_PREFIX: tl.constexpr,
                 BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
        tile = tl.load(Active + tl.program_id(0))
        head = tl.program_id(1)
        kh = head // (H // HK)
        rows = _query_rows(Tiles, tile, NQ, BQ)
        dims = tl.arange(0, BD)
        qc, end, starts, qseq, pe, offset, cut = _query_meta(Meta, rows, NQ)
        query = _load_tile(Q, rows, dims, NQ, head, H, D)
        m = tl.full((BQ,), -float("inf"), tl.float32)
        l = tl.full((BQ,), 0, tl.float32)
        acc = tl.full((BQ, BD), 0, tl.float32)
        for interval in tl.static_range(0 if HAS_PREFIX else 1, 2):
            if interval == 0:
                Key, Value, KeyClock, count = PK, PV, PC, NP
            else:
                Key, Value, KeyClock, count = K, V, KC, NK
            lo, hi = _key_range(interval, end, starts, pe, BK)
            for block in range(lo, hi, BK):
                cols = block + tl.arange(0, BK)
                key = _load_tile(Key, cols, dims, count, kh, HK, D)
                value = _load_tile(Value, cols, dims, count, kh, HK, D)
                score, _, _ = _scores(query, key, cols, count, KeyClock, KSeq, Bias, head,
                                      qc, end, starts, qseq, pe, offset, cut, interval == 0, SHARED,
                                      SCALE, HAS_BIAS)
                next_m = tl.maximum(m, tl.max(score, 1))
                safe_m = tl.where(next_m == -float("inf"), 0., next_m)
                p = tl.exp2(score - safe_m[:, None])
                alpha = tl.exp2(m - safe_m)
                acc = _weighted_dot(p, value, acc * alpha[:, None])
                l = l * alpha + tl.sum(p, 1)
                m = next_m
        safe_l = tl.where(l > 0, l, 1.)
        _store_tile(O, acc / safe_l[:, None], rows, dims, NQ, head, H, D)
        tl.store(LSE + rows * H + head, tl.where(l > 0, m + tl.log2(safe_l), 0.), rows < NQ)

    @triton.jit
    def _derivatives(score, value, do, lse, delta, visible):
        p = tl.where(visible, tl.exp2(score - lse[:, None]), 0.)
        dp = tl.dot(do, tl.trans(value), input_precision="ieee")
        return p, tl.where(visible, p * (dp - delta[:, None]), 0.)

    @triton.jit
    def _backward_q(Q, K, V, PK, PV, Meta, KC, PC, KSeq, Tiles, Active, Bias, LSE,
                    DO, DQ, Delta, Partial, NQ, NK, NP, H: tl.constexpr, HK: tl.constexpr,
                    D: tl.constexpr, SCALE: tl.constexpr, HAS_BIAS: tl.constexpr, SHARED: tl.constexpr,
                    HAS_PREFIX: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
        active_idx, head = tl.program_id(0), tl.program_id(1)
        kh = head // (H // HK)
        rows = _query_rows(Tiles, tl.load(Active + active_idx), NQ, BQ)
        dims = tl.arange(0, BD)
        qc, end, starts, qseq, pe, offset, cut = _query_meta(Meta, rows, NQ)
        query = _load_tile(Q, rows, dims, NQ, head, H, D)
        do = _load_tile(DO, rows, dims, NQ, head, H, D)
        lse = tl.load(LSE + rows * H + head, rows < NQ, 0)
        # Center at the first visible dP. The O-dot-dO identity loses exact
        # cancellation for a single key or identical values across intervals.
        delta_num = tl.full((BQ,), 0, tl.float32)
        p_sum = tl.full((BQ,), 0, tl.float32)
        dp_ref = tl.full((BQ,), 0, tl.float32)
        has_ref = tl.full((BQ,), 0, tl.int32)
        col_ix = tl.arange(0, BK)
        for interval in tl.static_range(0 if HAS_PREFIX else 1, 2):
            if interval == 0:
                Key, Value, KeyClock, count = PK, PV, PC, NP
            else:
                Key, Value, KeyClock, count = K, V, KC, NK
            lo, hi = _key_range(interval, end, starts, pe, BK)
            for block in range(lo, hi, BK):
                cols = block + col_ix
                key = _load_tile(Key, cols, dims, count, kh, HK, D)
                value = _load_tile(Value, cols, dims, count, kh, HK, D)
                score, _, visible = _scores(
                    query, key, cols, count, KeyClock, KSeq, Bias, head,
                    qc, end, starts, qseq, pe, offset, cut, interval == 0, SHARED, SCALE, HAS_BIAS,
                )
                p = tl.where(visible, tl.exp2(score - lse[:, None]), 0.)
                dp = tl.dot(do, tl.trans(value), input_precision="ieee")
                row_vis = tl.sum(visible.to(tl.int32), 1) > 0
                take_ref = (has_ref == 0) & row_vis
                first_col = tl.min(tl.where(visible, col_ix[None, :], BK), 1)
                block_ref = tl.sum(tl.where(col_ix[None, :] == first_col[:, None], dp, 0.), 1)
                dp_ref = tl.where(take_ref, block_ref, dp_ref)
                has_ref = tl.where(row_vis, 1, has_ref)
                delta_num += tl.sum(tl.where(visible, p * (dp - dp_ref[:, None]), 0.), 1)
                p_sum += tl.sum(p, 1)
        delta = tl.where(p_sum > 0, dp_ref + delta_num / p_sum, 0.)
        tl.store(Delta + rows * H + head, delta, rows < NQ)
        dq = tl.full((BQ, BD), 0, tl.float32)
        bins = tl.arange(0, 64)
        db = tl.full((64,), 0, tl.float32)
        for interval in tl.static_range(0 if HAS_PREFIX else 1, 2):
            if interval == 0:
                Key, Value, KeyClock, count = PK, PV, PC, NP
            else:
                Key, Value, KeyClock, count = K, V, KC, NK
            lo, hi = _key_range(interval, end, starts, pe, BK)
            for block in range(lo, hi, BK):
                cols = block + col_ix
                key = _load_tile(Key, cols, dims, count, kh, HK, D)
                value = _load_tile(Value, cols, dims, count, kh, HK, D)
                score, bucket, visible = _scores(
                    query, key, cols, count, KeyClock, KSeq, Bias, head,
                    qc, end, starts, qseq, pe, offset, cut, interval == 0, SHARED, SCALE, HAS_BIAS,
                )
                _, ds = _derivatives(score, value, do, lse, delta, visible)
                dq = _weighted_dot(ds, key, dq)
                if HAS_BIAS:
                    first = tl.min(tl.min(tl.where(visible, bucket, 60), 1), 0)
                    last = tl.max(tl.max(tl.where(visible, bucket, -1), 1), 0)
                    for b in range(first, last + 1):
                        subtotal = tl.sum(tl.sum(tl.where(bucket == b, ds, 0.), 1), 0)
                        db += tl.where(bins == b, subtotal, 0.)
        _store_tile(DQ, dq * SCALE, rows, dims, NQ, head, H, D)
        if HAS_BIAS:
            tl.store(Partial + (active_idx * H + head) * 60 + bins, db, bins < 60)

    @triton.jit
    def _backward_kv(Q, K, V, Meta, KC, KSeq, Tiles, TileCu, Order, First, Bias, LSE, DO, Delta, DK, DV,
                     NQ, NK, NT, H: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                     SCALE: tl.constexpr, HAS_BIAS: tl.constexpr, IS_PREFIX: tl.constexpr,
                     SHARED: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr):
        block, kh = tl.program_id(0) * BK, tl.program_id(1)
        cols = block + tl.arange(0, BK)
        dims = tl.arange(0, BD)
        key = _load_tile(K, cols, dims, NK, kh, HK, D)
        value = _load_tile(V, cols, dims, NK, kh, HK, D)
        dk = tl.full((BK, BD), 0, tl.float32)
        dv = tl.full((BK, BD), 0, tl.float32)
        if IS_PREFIX or SHARED:
            lo, hi = tl.load(First + tl.program_id(0)), NT
        else:
            first_seq = tl.load(KSeq + block)
            last_seq = tl.load(KSeq + tl.minimum(block + BK, NK) - 1)
            lo = tl.load(TileCu + first_seq)
            hi = tl.load(TileCu + last_seq + 1)
        for index in range(lo, hi):
            if IS_PREFIX or SHARED:
                tile = tl.load(Order + index)
                reads_block = True
            else:
                tile = index
                reads_block = tl.load(Tiles + tile * 4 + 2) > block
            if reads_block:
                rows = _query_rows(Tiles, tile, NQ, BQ)
                qc, end, starts, qseq, pe, offset, cut = _query_meta(Meta, rows, NQ)
                for group in tl.static_range(H // HK):
                    head = kh * (H // HK) + group
                    query = _load_tile(Q, rows, dims, NQ, head, H, D)
                    do = _load_tile(DO, rows, dims, NQ, head, H, D)
                    lse = tl.load(LSE + rows * H + head, rows < NQ, 0)
                    delta = tl.load(Delta + rows * H + head, rows < NQ, 0)
                    score, _, visible = _scores(
                        query, key, cols, NK, KC, KSeq, Bias, head, qc, end, starts, qseq, pe, offset, cut,
                        IS_PREFIX, SHARED, SCALE, HAS_BIAS,
                    )
                    p, ds = _derivatives(score, value, do, lse, delta, visible)
                    dk = _weighted_dot(tl.trans(ds), query, dk)
                    dv = _weighted_dot(tl.trans(p), do, dv)
        _store_tile(DK, dk * SCALE, cols, dims, NK, kh, HK, D)
        _store_tile(DV, dv, cols, dims, NK, kh, HK, D)

    @triton.jit
    def _backward_bias(Partial, DB, na, H: tl.constexpr):
        head, bucket = tl.program_id(0), tl.program_id(1)
        total = tl.full((), 0, tl.float32)
        for tile in range(na):
            total += tl.load(Partial + (tile * H + head) * 60 + bucket)
        tl.store(DB + head * 60 + bucket, total)


def _launch_config(arch, dtype, bd, h, hk):
    small_shared_memory = (8, 0) < arch < (9, 0)
    wide_fp32 = bd >= 128 and dtype == torch.float32
    if wide_fp32 or (small_shared_memory and (bd >= 128 or (bd >= 64 and dtype == torch.float32))):
        return 32, 1, 1
    # KV backward unrolls the query heads in each group, increasing shared memory use.
    kv_stages = 2 if bd >= 128 and h > hk else 3
    return 64, 3, kv_stages


def _query_tiles(meta, q_cu, bq):
    """Partition each sequence independently. A Q tile reads at most one private tail."""
    nq = meta.shape[0]
    lengths = q_cu.diff()
    tile_cu = torch.nn.functional.pad(((lengths + bq - 1) // bq).cumsum(0), (1, 0))
    # Each boundary adds at most one tile. Surplus entries are empty and the
    # launch shape is available on the host without synchronizing CUDA.
    capacity = min(nq, (nq + bq - 1) // bq + lengths.numel() - 1)
    tiles = torch.arange(capacity, device=meta.device)
    seq = torch.searchsorted(tile_cu[1:], tiles, right=True).clamp_max(lengths.numel() - 1)
    start = q_cu[seq] + (tiles - tile_cu[seq]) * bq
    stop = torch.minimum(start + bq, q_cu[seq + 1])
    row_seq = meta[:, 3]
    row_tile = tile_cu[row_seq] + (torch.arange(nq, device=meta.device) - q_cu[row_seq]) // bq
    # Exclusive physical ends in the respective KV tensors.
    tail_end = torch.where(meta[:, 1] > 0, meta[:, 2] + meta[:, 1], 0)
    ends = torch.stack((tail_end, meta[:, 4]), dim=1)
    maxima = ends.new_zeros(capacity, 2).scatter_reduce_(
        0, row_tile[:, None].expand_as(ends), ends, reduce="amax")
    return torch.cat((start[:, None], stop[:, None], maxima), dim=1).int(), tile_cu.int()


def _shared_tile_order(max_ends, nk, bk):
    # For physical K block j, exactly order[first[j]:] have a visible key.
    # Sorting works even when a later sibling returns to a shorter prefix.
    ends, order = max_ends.sort(stable=True)
    blocks = torch.arange(0, nk, bk, device=ends.device, dtype=ends.dtype)
    return order.int(), torch.searchsorted(ends, blocks, right=True, out_int32=True)


class _TritonEventBiasAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pk, pv, kc, pc, meta, k_seq, q_cu, bias, scale, shared, visible_rows):
        nq, h, d = q.shape
        nk, hk, np = k.shape[0], k.shape[1], pk.shape[0]
        bd = max(16, triton.next_power_of_2(d))
        arch = torch.cuda.get_device_capability(q.device)
        bq, stages, kv_stages = _launch_config(arch, q.dtype, bd, h, hk)
        bk = bq
        tiles, tile_cu = _query_tiles(meta, q_cu, bq)
        if visible_rows is None:
            active = tiles[:, 2:].any(1).nonzero(as_tuple=True)[0].int()
        elif not len(visible_rows):
            active = tiles.new_empty(0)
        elif len(visible_rows) == nq or q_cu.numel() > 2:
            active = torch.arange(len(tiles), dtype=torch.int32, device=q.device)
        else:
            active = torch.tensor(tuple(dict.fromkeys(row // bq for row in visible_rows)),
                                  dtype=torch.int32, device=q.device)
        original_o = torch.zeros_like(q, dtype=torch.float32)
        lse = torch.zeros(q.shape[:2], device=q.device, dtype=torch.float32)
        bias_arg = bias if bias is not None else q.new_empty(0)
        if active.numel():
            _forward[(active.numel(), h)](
                q, k, v, pk, pv, meta, kc, pc, k_seq, tiles, active, bias_arg, original_o, lse, nq, nk, np,
                h, hk, d, scale, bias is not None, shared, np != 0, bq, bk, bd,
                num_stages=stages,
            )
        ctx.save_for_backward(q, k, v, pk, pv, kc, pc, meta, k_seq, tiles, tile_cu, bias_arg, active, lse)
        ctx.scale, ctx.has_bias, ctx.shared = scale, bias is not None, shared
        ctx.blocks = bq, bk, bd, stages, kv_stages
        return original_o.to(q.dtype)

    @staticmethod
    def backward(ctx, grad):
        q, k, v, pk, pv, kc, pc, meta, k_seq, tiles, tile_cu, bias, active, lse = ctx.saved_tensors
        nq, h, d = q.shape
        nk, hk, np, na = k.shape[0], k.shape[1], pk.shape[0], active.numel()
        bq, bk, bd, stages, kv_stages = ctx.blocks
        grad = grad.contiguous()
        dq = torch.zeros_like(q)
        delta = torch.zeros_like(lse)
        partial = q.new_empty((na, h, 60), dtype=torch.float32) if ctx.has_bias else q.new_empty(0)
        dbias = torch.empty_like(bias, dtype=torch.float32)
        if na:
            _backward_q[(na, h)](
                q, k, v, pk, pv, meta, kc, pc, k_seq, tiles, active, bias, lse,
                grad, dq, delta, partial, nq, nk, np, h, hk, d, ctx.scale, ctx.has_bias,
                ctx.shared, np != 0, bq, bk, bd,
                num_stages=stages,
            )
        grads = []
        for is_prefix, keys, values, clocks in ((False, k, v, kc), (True, pk, pv, pc)):
            if na and keys.shape[0]:
                dk, dv = torch.empty_like(keys), torch.empty_like(values)
                order, first = (_shared_tile_order(tiles[:, 3 if is_prefix else 2], keys.shape[0], bk)
                                if is_prefix or ctx.shared else (tile_cu, tile_cu))
                _backward_kv[(triton.cdiv(keys.shape[0], bk), hk)](
                    q, keys, values, meta, clocks, k_seq, tiles, tile_cu, order, first, bias, lse, grad, delta, dk, dv,
                    nq, keys.shape[0], len(tiles), h, hk, d, ctx.scale, ctx.has_bias, is_prefix, ctx.shared,
                    bq, bk, bd, num_stages=kv_stages,
                )
            else:
                dk, dv = torch.zeros_like(keys), torch.zeros_like(values)
            grads.extend((dk, dv))
        if ctx.has_bias:
            _backward_bias[(h, 60)](partial, dbias, na, h)
        return dq, *grads, None, None, None, None, None, (
            dbias.to(bias.dtype) if ctx.has_bias else None), None, None, None


def triton_event_bias_attention(q, k, v, qc, kc, end, starts, bias, scale, *,
                                q_cu_seqlens=None, k_cu_seqlens=None, prefix_k=None, prefix_v=None,
                                prefix_k_clock=None, prefix_visible_end=None, k_seq_shared=False,
                                seq_k_clock_offset=None, seq_k_clock_cut=None, visible_rows=None):
    if triton is None or not q.is_cuda:
        raise RuntimeError("event attention fast backend requires CUDA + triton")
    dtype = q.dtype if q.dtype in (torch.bfloat16, torch.float16) else torch.float32
    nq, nk = q.shape[0], k.shape[0]
    zero = qc.new_zeros(nq)
    if starts is None:
        starts = zero
    q_seq = zero
    k_seq = kc.new_zeros(nk, dtype=torch.int32)
    offset = cut = zero
    if q_cu_seqlens is None:
        q_cu_seqlens = qc.new_tensor([0, nq])
    else:
        q_seq = torch.searchsorted(q_cu_seqlens[1:], torch.arange(nq, device=q.device), right=True)
        if k_seq_shared:
            offset = seq_k_clock_offset[q_seq]
            if seq_k_clock_cut is not None:
                cut = seq_k_clock_cut[q_seq]
        else:
            starts = k_cu_seqlens[q_seq]
            k_seq = torch.searchsorted(k_cu_seqlens[1:], torch.arange(nk, device=k.device),
                                       right=True, out_int32=True)
    if prefix_k is None:
        prefix_k, prefix_v, prefix_k_clock = k[:0], v[:0], kc[:0]
        prefix_visible_end = zero
    meta = torch.stack((qc, end, starts, q_seq, prefix_visible_end, offset, cut), dim=1).long()
    return _TritonEventBiasAttention.apply(
        *(x.to(dtype).contiguous() for x in (q, k, v, prefix_k, prefix_v)),
        kc.contiguous(), prefix_k_clock.contiguous(), meta, k_seq, q_cu_seqlens.contiguous(),
        None if bias is None else bias.contiguous(), scale, k_seq_shared, visible_rows,
    ).to(q.dtype)
