"""CUDA decode kernels over window-owned KV and indexed recurrent state."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from questra_core.ops.event_bias_attn_triton import _distance_bucket, _weighted_dot


@triton.jit
def indexed_inplace_gdn_recurrent_kernel(Q, K, V, G, Eta, State, Slots, Out,
                                        HEADS: tl.constexpr, D: tl.constexpr,
                                        BK: tl.constexpr, BV: tl.constexpr):
    row, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(Slots + row)
    v = block * BV + tl.arange(0, BV)
    row_head = row * HEADS + head
    raw = tl.full((BV,), 0, tl.float32)
    if slot >= 0:
        k = tl.arange(0, BK)
        offset = ((slot * HEADS + head).to(tl.int64) * D + v[:, None]) * D + k[None, :]
        mask = (v[:, None] < D) & (k[None, :] < D)
        decay = tl.exp(tl.load(G + row_head))
        old = tl.load(State + offset, mask, 0) * decay
        key = tl.load(K + row_head * D + k, k < D, 0).to(tl.float32)
        query = tl.load(Q + row_head * D + k, k < D, 0).to(tl.float32)
        value = tl.load(V + row_head * D + v, v < D, 0).to(tl.float32)
        error = value - tl.sum(old * key[None, :], 1)
        beta = tl.load(Eta + row_head)
        updated = old + (beta * error[:, None]) * key[None, :]
        tl.store(State + offset, updated, mask)
        raw = tl.sum(updated * query[None, :], 1)
    tl.store(Out + row_head * D + v, raw, v < D)


def indexed_recurrent(q, k, v, g, eta, state, slots):
    b, h, d = q.shape
    out = torch.empty_like(q)
    indexed_inplace_gdn_recurrent_kernel[(b, h, triton.cdiv(d, 16))](
        q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), eta.contiguous(),
        state, slots.contiguous(), out, h, d, triton.next_power_of_2(d), 16,
        num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _grouped_world(Q, K, V, Birth, Bias, Desc, Groups, Partial,
                   HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                   GROUP: tl.constexpr, SPLITS: tl.constexpr, SPAN: tl.constexpr,
                   BM: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, BIAS: tl.constexpr):
    group, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    repeat: tl.constexpr = HQ // HK
    lane = tl.arange(0, BM)
    dim = tl.arange(0, BD)
    ri = lane // repeat
    row = tl.load(Groups + group * GROUP + ri, ri < GROUP, -1)
    if tl.max(row, 0) >= 0:
        qh = head * repeat + lane % repeat
        base = tl.load(Desc + row * 6, row >= 0, 0)
        length = tl.load(Desc + row * 6 + 1, row >= 0, 0)
        clock = tl.load(Desc + row * 6 + 4, row >= 0, 0)
        q = tl.load(Q + (row[:, None] * HQ + qh[:, None]) * D + dim[None, :],
                    (row[:, None] >= 0) & (dim[None, :] < D), 0)
        first = split * SPAN
        stop = tl.minimum(first + SPAN, tl.max(length, 0))
        start = tl.max(base, 0)
        high = tl.full((BM,), float("-inf"), tl.float32)
        denom = tl.full((BM,), 0, tl.float32)
        acc = tl.full((BM, BD), 0, tl.float32)
        for block in range(first, stop, BK):
            ix = block + tl.arange(0, BK)
            addr = ((start + ix).to(tl.int64) * HK + head)[:, None] * D + dim[None, :]
            load = (ix[:, None] < stop) & (dim[None, :] < D)
            k = tl.load(K + addr, load, 0)
            v = tl.load(V + addr, load, 0)
            scores = tl.dot(q, tl.trans(k), input_precision="ieee") * (D ** -0.5)
            valid = ix[None, :] < length[:, None]
            if BIAS:
                birth = tl.load(Birth + start + ix, ix < stop, 0)
                bucket = _distance_bucket(tl.maximum(clock[:, None] - birth[None, :], 0))
                scores += tl.load(Bias + qh[:, None] * 60 + bucket)
            scores = tl.where(valid, scores * 1.4426950408889634, float("-inf"))
            next_high = tl.maximum(high, tl.max(scores, 1))
            safe_high = tl.where(next_high == float("-inf"), 0, next_high)
            retain = tl.exp2(high - safe_high)
            prob = tl.exp2(scores - safe_high[:, None])
            acc = _weighted_dot(prob, v, acc * retain[:, None])
            denom = denom * retain + tl.sum(prob, 1)
            high = next_high
        dest = ((row * HQ + qh) * SPLITS + split) * (D + 2)
        tl.store(Partial + dest[:, None] + dim[None, :], acc,
                 (row[:, None] >= 0) & (dim[None, :] < D))
        tl.store(Partial + dest + D, high, row >= 0)
        tl.store(Partial + dest + D + 1, denom, row >= 0)


@triton.jit
def _merge_world(Partial, Desc, Out, HQ: tl.constexpr, D: tl.constexpr,
                 BD: tl.constexpr, SPLITS: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    dim = tl.arange(0, BD)
    acc = tl.full((BD,), 0, tl.float32)
    denom = 0.0
    if tl.load(Desc + row * 6 + 1) > 0:
        high = float("-inf")
        base = (row * HQ + head) * SPLITS * (D + 2)
        for split in range(SPLITS):
            start = base + split * (D + 2)
            part_denom = tl.load(Partial + start + D + 1)
            if part_denom > 0:
                part_high = tl.load(Partial + start + D)
                next_high = tl.maximum(high, part_high)
                retain = tl.exp2(high - next_high)
                add = tl.exp2(part_high - next_high)
                acc = acc * retain + tl.load(Partial + start + dim, dim < D, 0) * add
                denom = denom * retain + part_denom * add
                high = next_high
    tl.store(Out + (row * HQ + head) * D + dim, acc / tl.where(denom > 0, denom, 1), dim < D)


@triton.jit
def _dual_self(Q, K, V, Birth, Bias, Desc, Out, HQ: tl.constexpr, HK: tl.constexpr,
               D: tl.constexpr, BD: tl.constexpr, BK: tl.constexpr, BIAS: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    desc = Desc + row * 6
    clock = tl.load(desc + 4)
    dim = tl.arange(0, BD)
    q = tl.load(Q + (row * HQ + head) * D + dim, dim < D, 0).to(tl.float32)
    acc = tl.full((BD,), 0, tl.float32)
    high = float("-inf")
    denom = 0.0
    for segment in tl.static_range(2):
        start = tl.load(desc + segment * 2)
        length = tl.load(desc + segment * 2 + 1)
        for block in range(0, length, BK):
            ix = block + tl.arange(0, BK)
            kh = head // (HQ // HK)
            addr = ((start + ix).to(tl.int64) * HK + kh)[:, None] * D + dim[None, :]
            mask = (ix[:, None] < length) & (dim[None, :] < D)
            key = tl.load(K + addr, mask, 0).to(tl.float32)
            value = tl.load(V + addr, mask, 0).to(tl.float32)
            scores = tl.sum(key * q[None, :], 1) * (D ** -0.5)
            if BIAS:
                birth = tl.load(Birth + start + ix, ix < length, 0)
                scores += tl.load(Bias + head * 60 + _distance_bucket(tl.maximum(clock - birth, 0)))
            scores = tl.where(ix < length, scores, float("-inf"))
            next_high = tl.maximum(high, tl.max(scores, 0))
            retain = tl.exp(high - next_high)
            prob = tl.exp(scores - next_high)
            high = next_high
            denom = denom * retain + tl.sum(prob, 0)
            acc = acc * retain + tl.sum(prob[:, None] * value, 0)
    tl.store(Out + (row * HQ + head) * D + dim, acc / tl.where(denom > 0, denom, 1), dim < D)


def world_groups(bases, width):
    """Each group shares one World range but retains per-row visible ends."""
    by_base = {}
    for row, base in enumerate(bases):
        if base is not None:
            by_base.setdefault(base, []).append(row)
    groups = []
    for rows in by_base.values():
        for start in range(0, len(rows), width):
            group = rows[start:start+width]
            groups.append(group + [-1] * (width - len(group)))
    return groups


class Workspace:
    def __init__(self, model):
        self.model = model

    def prepare(self, desc, pool, stream):
        device = self.model.device
        rows = torch.tensor([r[5] for r in desc], dtype=torch.long, device=device)
        positions = torch.tensor([r[1] + r[3] - 1 for r in desc], dtype=torch.long, device=device)
        descriptors = torch.tensor(desc, dtype=torch.int32, device=device)
        # Keep the dot layout independent of how many decode slots were filled.
        width = 32
        groups = None if stream else torch.tensor(world_groups([r[0] for r in desc], width),
                                                    dtype=torch.int32, device=device)
        return rows, positions, (descriptors, pool.births, groups, pool.shape[2])

    def attend(self, q, k, v, packed, layer, path, *, split_world=True):
        desc, births, groups, capacity = packed
        b, h, d = q.shape
        kv = k.shape[1]
        config = self.model.config
        bias = getattr(self.model.layers[layer], path + "_event_bias") if config.enable_event_bias and path != "ww" else None
        out = torch.empty_like(q)
        dim = triton.next_power_of_2(d)
        if groups is None:
            _dual_self[(b, h)](q, k, v, births, bias, desc.contiguous(), out, h, kv, d, dim, 32,
                               bias is not None, num_warps=4)
        else:
            span = 1024 if split_world else max(64, triton.cdiv(capacity, 64) * 64)
            splits = max(1, triton.cdiv(capacity, span))
            part = torch.empty((b, h, splits, d + 2), dtype=torch.float32, device=q.device)
            width = groups.shape[1]
            _grouped_world[(groups.shape[0], kv, splits)](
                q, k, v, births, bias, desc.contiguous(), groups, part, h, kv, d, width, splits,
                span, max(16, triton.next_power_of_2(width * (h // kv))), 64, max(16, dim),
                bias is not None, num_warps=4, num_stages=1 if q.dtype == torch.float32 else 3)
            _merge_world[(b, h)](part, desc.contiguous(), out, h, d, dim, splits, num_warps=1)
        return out


@triton.jit
def _coordinate_uniform(seed, counter):
    z = seed.to(tl.uint64) + (counter.to(tl.uint64) + 1) * tl.full((), 0x9E3779B97F4A7C15, tl.uint64)
    z = (z ^ (z >> 30)) * tl.full((), 0xBF58476D1CE4E5B9, tl.uint64)
    z = (z ^ (z >> 27)) * tl.full((), 0x94D049BB133111EB, tl.uint64)
    z ^= z >> 31
    u = ((z >> 11).to(tl.float64) + 0.5) * 1.1102230246251565e-16
    return tl.minimum(u, tl.full((), 0.9999999999999999, tl.float64))


@triton.jit
def _draw(SelfLogits, ExitLogits, Seed, Step, Slots, Script, Indices, LogQ,
          plain_n, limit, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.arange(0, BLOCK)
    token = -1
    logq = 0.0
    if tl.load(Slots + row) >= 0:
        t = tl.load(Step + row)
        seed = tl.load(Seed + row)
        token = tl.load(Script + row * limit + t)
        exit = tl.load(ExitLogits + row).to(tl.float64)
        high = exit
        start = 0
        while start < plain_n:
            logits = tl.load(SelfLogits + row * plain_n + start + ix, start + ix < plain_n,
                             float("-inf")).to(tl.float64)
            high = tl.maximum(high, tl.max(logits, 0))
            start += BLOCK
        has_finite = high > float("-inf")
        safe_high = tl.where(has_finite, high, 0.0)
        content_total = tl.full((), 0.0, tl.float64)
        last_positive = -1
        start = 0
        while start < plain_n:
            valid = start + ix < plain_n
            logits = tl.load(SelfLogits + row * plain_n + start + ix, valid,
                             float("-inf")).to(tl.float64)
            mass = libdevice.exp(logits - safe_high)
            block_total = tl.sum(mass, 0)
            content_total += block_total
            block_last = tl.max(tl.where(mass > 0.0, start + ix, -1), 0)
            last_positive = tl.where(block_last >= 0, block_last, last_positive)
            start += BLOCK
        exit_mass = libdevice.exp(exit - safe_high)
        total = content_total + exit_mass
        if token < 0:
            u_exit = _coordinate_uniform(seed, 2*t)
            if (content_total <= 0.0) | (u_exit * total < exit_mass):
                token = plain_n
            else:
                target = _coordinate_uniform(seed, 2*t+1) * content_total
                prefix = tl.full((), 0.0, tl.float64)
                start = 0
                while (start < plain_n) & (token < 0):
                    valid = start + ix < plain_n
                    logits = tl.load(SelfLogits + row * plain_n + start + ix, valid,
                                     float("-inf")).to(tl.float64)
                    mass = libdevice.exp(logits - safe_high)
                    block_total = tl.sum(mass, 0)
                    if prefix + block_total > target:
                        hit = (mass > 0.0) & (prefix + tl.cumsum(mass, 0) > target)
                        found = tl.min(tl.where(hit, start + ix, plain_n), 0)
                        block_last_pos = tl.max(tl.where(mass > 0.0, start + ix, -1), 0)
                        token = tl.where(found < plain_n, found,
                                         tl.where(block_last_pos >= 0, block_last_pos, -1))
                    prefix += block_total
                    start += BLOCK
                fallback = tl.where(last_positive >= 0, last_positive, plain_n)
                token = tl.where(token < 0, fallback, token)
        chosen = tl.load(SelfLogits + row * plain_n + token, token < plain_n, 0).to(tl.float64)
        chosen = tl.where(token == plain_n, exit, chosen)
        logq = tl.where(
            total > 0.0,
            (chosen - safe_high - libdevice.log(total)).to(tl.float32),
            float("-inf"),
        )
    tl.store(Indices + row, token)
    tl.store(LogQ + row, logq)


def draw(plain, exit_logits, seeds, steps, slots, scripts):
    n, vocab = plain.shape
    indices = torch.empty(n, dtype=torch.int32, device=plain.device)
    logq = torch.empty(n, dtype=torch.float32, device=plain.device)
    _draw[(n,)](plain, exit_logits, seeds.contiguous(), steps.contiguous(), slots.contiguous(),
                scripts, indices, logq, vocab, scripts.shape[1], 512, num_warps=4,
                enable_fp_fusion=False)
    return indices, logq


@triton.jit
def _write_rows(Source, Destination, Address, Valid, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    if tl.load(Valid + row):
        offset = block * BLOCK + tl.arange(0, BLOCK)
        address = tl.load(Address + row).to(tl.int64)
        x = tl.load(Source + row * WIDTH + offset, offset < WIDTH, 0)
        tl.store(Destination + address * WIDTH + offset, x, offset < WIDTH)


def write_rows(source, destination, addresses, valid):
    n = source.shape[0]
    width = source.numel() // n
    _write_rows[(n, triton.cdiv(width, 256))](source.contiguous(), destination, addresses.contiguous(),
        valid.contiguous(), width, 256, num_warps=4)
