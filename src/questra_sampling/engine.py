"""Batched incremental Questra arithmetic over indexed physical KV and GDN."""
from dataclasses import dataclass
from itertools import accumulate

import torch

from questra_core.buckets import distance_to_bucket_tensor
from questra_core.ops.gdn import gdn_vectors, independent_gdn
from questra_core.protocol import OutputMode


@dataclass
class DecodeBatch:
    """Static slot buffers shared by eager ticks and graph replays."""

    meta: torch.Tensor
    top: torch.Tensor
    seeds: torch.Tensor
    script: torch.Tensor
    output: torch.Tensor
    groups: torch.Tensor

    # The first six columns are the World, Self prefix and private tail ranges.
    COLUMNS = 16
    CLOCK, PREV, LAST_WORLD, LAST_G, MODE, SLOT, STEP, CONTENT, LIMIT, PRIVATE = range(6, COLUMNS)

    @classmethod
    def allocate(cls, pool, width):
        limit = pool.shape[-1]
        device = pool.model.device
        group_width = 32
        # Splitting any window into 32-row groups adds at most one partial per window.
        group_count = min(width, pool.shape[0] + (width - 1) // group_width)
        return cls(torch.zeros((width, cls.COLUMNS), dtype=torch.int32, device=device),
                   pool.keys.new_zeros((width, pool.model.config.hidden_size)),
                   torch.zeros(width, dtype=torch.int64, device=device),
                   torch.full((width, limit), -1, dtype=torch.int32, device=device),
                   torch.empty((width, limit, 3), dtype=torch.float32, device=device),
                   torch.full((group_count, group_width), -1, dtype=torch.int32, device=device))

    def reset(self):
        self.meta.zero_()
        self.meta[:, self.SLOT] = -1
        self.groups.fill_(-1)


@dataclass
class WorldReads:
    """One cut's query rows address one physical prefix and its sibling tails."""
    keys: slice | torch.Tensor
    births: torch.Tensor
    end: torch.Tensor
    metadata: dict
    prefix: slice | None = None

    def reduce(self, layer, query, k, v, clocks, path, backend):
        extra = {} if self.prefix is None else {"prefix_k": k[self.prefix], "prefix_v": v[self.prefix]}
        return layer.attention_values(query, (k[self.keys], v[self.keys]), clocks, self.births, self.end,
                                      path=path, backend=backend, validate=False, **extra, **self.metadata)


class Engine:
    def __init__(self, model, backend):
        self.model = model
        self.c = model.config
        self.workspace = None
        if backend != "reference":
            from .kernels import Workspace
            self.workspace = Workspace(model)

    def prepare(self, pool, rows, stream):
        desc = [(*pool.ranges(row, stream), row.clock, i) for i, row in enumerate(rows)]
        desc = [d for d in desc if d[1] + d[3]]
        if not desc:
            return None
        if self.workspace:
            return self.workspace.prepare(desc, pool, stream)
        return (self.model.ints([d[5] for d in desc]), self.model.ints([d[1]+d[3]-1 for d in desc]), desc)

    def attention(self, x, pool, meta, i, path):
        if meta is None:
            return torch.zeros_like(x)
        rows, positions, packed = meta
        layer = self.model.layers[i]
        xbar, q = layer.attention_query(x if rows is None else x[rows], positions, path)
        k, v = pool.keys[i], pool.values[i]
        if self.workspace:
            out = self.workspace.attend(q, k, v, packed, i, path)
        else:
            outputs = []
            for qr, (base, length, extra, used, clock, _) in zip(q.split(1), packed):
                prefix = slice(base, base + length)
                tail = slice(extra, extra + used)
                outputs.append(layer.attention_values(qr, (k[tail], v[tail]), self.model.ints([clock]),
                    pool.births[tail], self.model.ints([used]), path=path, backend="reference",
                    prefix_k=k[prefix], prefix_v=v[prefix], prefix_k_clock=pool.births[prefix],
                    prefix_visible_end=self.model.ints([length]), visible_rows=[0], validate=False))
            out = torch.cat(outputs)
        result = layer.attention_output(xbar, out, path)
        return result if rows is None else torch.zeros_like(x).index_copy_(0, rows, result)

    def gdn(self, block, x, buckets, initial, slots=None):
        if not self.workspace:
            value, post = block(x[:, None], None, initial, "reference", _buckets=buckets[:, None])
            return value[:, 0], post
        from .kernels import indexed_recurrent
        q, k, v, g, eta = block.projections(x, buckets)
        q, k, v = gdn_vectors(q, k, v)
        state = initial
        if slots is None:
            state = initial.clone(memory_format=torch.contiguous_format)
            slots = torch.arange(len(x), dtype=torch.int32, device=x.device)
        dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
        raw = indexed_recurrent(q.to(dtype), k.to(dtype), v.to(dtype), g, eta, state, slots)
        return block.output(x, raw), state

    def compute(self, pool, rows):
        """Advance GDN in its own slot. All branches consume this same post-G cut."""
        m, c = self.model, self.c
        if len({r.state_slot for r in rows}) != len(rows):
            raise ValueError("GDN state slots must be distinct within a batch")
        if not self.workspace and len(rows) > 1:
            # A reference row must take the same GEMV path at every batch size.
            return torch.cat([self.compute(pool, [row]) for row in rows])
        ids = [r.last_world_id if r.mode == OutputMode.WORLD else r.prev_id for r in rows]
        g = m.g_input(ids, m.ints([r.mode for r in rows]))
        delta = m.ints([0 if r.last_g_clock is None else r.clock-r.last_g_clock for r in rows])
        buckets = distance_to_bucket_tensor(delta, validate_non_negative=False).long()
        world = self.prepare(pool, rows, False)
        self_meta = self.prepare(pool, rows, True) if c.enable_gs else None
        slots = m.ints([r.state_slot for r in rows])
        if self.workspace:
            slots = slots.int()
        top = m.self_mod_norm(torch.stack([r.self_top for r in rows]))
        visible = m.ints([r.self_len + r.tail_len for r in rows])[:, None] > 0
        hidden = self._compute(pool, g, buckets, world, self_meta, slots, top, visible)
        for r in rows:
            r.last_g_clock = r.clock
        return hidden

    def _compute(self, pool, g, buckets, world, self_meta, slots, top, visible):
        m, c = self.model, self.c
        for i, layer in enumerate(m.layers):
            if c.enable_gs:
                g = g + self.attention(g, pool, self_meta, i, "gs")
            g = g + self.attention(g, pool, world, i, "gw")
            if c.enable_gdn:
                x = layer.input_layernorm(g)
                if self.workspace:
                    value, _ = self.gdn(layer.gdn, x, buckets, pool.states[i], slots)
                else:
                    value, post = self.gdn(layer.gdn, x, buckets, pool.states[i].index_select(0, slots))
                    pool.states[i].index_copy_(0, slots, post)
                g = layer.add_gdn(g, value)
            x = layer.post_attention_layernorm(g)
            if c.enable_self_mod:
                x = torch.where(visible, layer.mod.apply_normalized(x, top), x)
            g = g + layer.ffn(x)
        return m.final_norm(g)

    def decode_tick(self, pool, batch):
        """An entire Self step with no host-dependent indexing or control flow."""
        from .kernels import draw, write_rows

        m, c = self.model, self.c
        wb, wn, sb, sn, tb, tn = batch.meta[:, :6].unbind(1)
        clock, prev, last_world, prev_g, mode, slot, step, content, limit, private = batch.meta[:, 6:].unbind(1)
        active = slot >= 0
        zero = torch.zeros_like(clock)

        def desc(base, length, tail, tail_len, valid, groups=None):
            length = torch.where(valid, length, 0)
            tail_len = torch.where(valid, tail_len, 0)
            packed = torch.stack((base, length, tail, tail_len, clock, zero), 1)
            return None, length + tail_len - 1, (packed, pool.births, groups, pool.shape[2])

        world = desc(wb, wn, zero, zero, active, batch.groups)
        selfs = desc(sb, sn, tb, tn, active) if c.enable_gs else None
        ids = torch.where(mode == OutputMode.WORLD, last_world, prev)
        g = m.g_input(ids, mode.long())
        buckets = distance_to_bucket_tensor(clock - prev_g, validate_non_negative=False).long()
        top = m.self_mod_norm(batch.top)
        h = self._compute(pool, g, buckets, world, selfs, slot, top, (sn + tn > 0)[:, None])
        logits, exit_logits = m.self_logits(h)
        token, logq = draw(logits, exit_logits, batch.seeds, step, slot, batch.script)
        writes = active & (token < c.plain_vocab_size)
        addresses = torch.where(private.bool(), tb + tn, sb + sn)
        # Only content rows append, including the final content token at the limit.
        write_rows(clock, pool.births, addresses, writes)
        sn_new = sn + (writes & ~private.bool()).int()
        tn_new = tn + (writes & private.bool()).int()
        positions = sn + tn
        local = desc(sb, sn_new, tb, tn_new, writes)
        reads = desc(wb, wn, zero, zero, writes, batch.groups) if c.enable_sw else None
        x = m.embed_tokens(token.clamp(0, c.plain_vocab_size-1), validate=False)
        for i, layer in enumerate(m.layers):
            k, v = layer.kv(x, positions)
            write_rows(k, pool.keys[i], addresses, writes)
            write_rows(v, pool.values[i], addresses, writes)
            if i == len(m.layers) - 1:
                write_rows(x, batch.top, torch.arange(len(x), device=x.device), writes)
                break
            x = x + self.attention(x, pool, local, i, "ss")
            if reads is not None:
                x = x + self.attention(x, pool, reads, i, "sw")
            x = x + layer.ffn(layer.post_attention_layernorm(x))

        emitted = torch.where(token == c.plain_vocab_size, c.to_world_token_id, token)
        output_rows = torch.arange(len(h), device=h.device) * batch.script.shape[1] + step
        write_rows(torch.stack((emitted, clock, logq), 1), batch.output.flatten(0, 1), output_rows, active)
        sn.copy_(sn_new)
        tn.copy_(tn_new)
        prev.copy_(torch.where(active, emitted, prev))
        prev_g.copy_(torch.where(active, clock, prev_g))
        clock.add_(active.int())
        step.add_(active.int())
        content.add_(writes.int())
        finished = ~writes | (content >= limit)
        slot.masked_fill_(finished, -1)
        mode.masked_fill_(finished, OutputMode.WORLD)

    def append_self(self, pool, rows, tokens):
        m = self.model
        if not self.workspace and len(rows) > 1:
            for row, token in zip(rows, tokens):
                self.append_self(pool, [row], [token])
            return
        pos = m.ints([r.self_len + r.tail_len for r in rows])
        x = m.embed_tokens(tokens, validate=False)
        addresses = m.ints([pool.append_address(r) for r in rows])
        pool.births[addresses] = m.ints([r.clock for r in rows]).int()
        local = self.prepare(pool, rows, True)
        world = self.prepare(pool, rows, False) if self.c.enable_sw else None
        for i, layer in enumerate(m.layers):
            k, v = layer.kv(x, pos)
            pool.keys[i].index_copy_(0, addresses, k)
            pool.values[i].index_copy_(0, addresses, v)
            if i == len(m.layers)-1:
                for r, top in zip(rows, x.unbind()):
                    r.self_top = top
                break
            x = x + self.attention(x, pool, local, i, "ss")
            if world is not None:
                x = x + self.attention(x, pool, world, i, "sw")
            x = x + layer.ffn(layer.post_attention_layernorm(x))
        for r, token in zip(rows, tokens):
            r.clock += 1
            r.prev_id = token

    def preencode_world(self, pool, row, tokens):
        """WW is causal and has no event bias. Only commit_world publishes births."""
        start = pool.ranges(row, False)[0]
        dest = slice(start, start + len(tokens))
        kv, _ = self.model.encode_world_content(tokens, backend="fast" if self.workspace else "reference")
        for i, (k, v) in enumerate(kv):
            pool.keys[i, dest].copy_(k)
            pool.values[i, dest].copy_(v)

    def commit_world(self, pool, row, tokens):
        if not tokens:
            return
        start, offset, _, _ = pool.ranges(row, False)
        n = len(tokens)
        pool.births[start+offset:start+offset+n] = self.model.ints(range(row.clock, row.clock+n))
        row.world_len += n
        row.clock += len(tokens)
        row.prev_id = row.last_world_id = tokens[-1]

    def _world_reads(self, pool, rows, n):
        m = self.model
        row = rows[0]
        start, cut, _, _ = pool.ranges(row, False)
        if any(r.window != row.window or r.world_len != cut for r in rows):
            raise ValueError("World score rows must share their cut and physical W prefix")
        offset = m.ints(range(n))
        clocks = m.ints([r.clock for r in rows])
        cu = m.ints(range(0, n * len(rows) + 1, n))
        end = (cut + offset).repeat(len(rows))
        shared = cut - row.load_len
        births = row.clock + m.ints(range(-row.load_len, n - 1))
        world = WorldReads(
            slice(start, start + cut + n - 1),
            torch.cat((pool.births[start:start + shared], births)), end,
            dict(q_cu_seqlens=cu, k_seq_shared=True, visible_rows=range(len(end)) if cut else None,
                 seq_k_clock_offset=clocks - row.clock,
                 seq_k_clock_cut=torch.full_like(clocks, shared)))
        spans = [pool.ranges(r, True) for r in rows]
        base = spans[0][0]
        prefix = slice(base, base + max(r.self_len for r in rows))
        tails = m.ints([a for _, _, base, used in spans for a in range(base, base + used)])
        prefix_end = m.ints([r.self_len for r in rows]).repeat_interleave(n)
        tail_end = m.ints([r.tail_len for r in rows]).repeat_interleave(n)
        selfs = WorldReads(tails, pool.births[tails], tail_end,
            dict(q_cu_seqlens=cu, k_cu_seqlens=m.ints(list(accumulate((r.tail_len for r in rows), initial=0))),
                 prefix_k_clock=pool.births[prefix], prefix_visible_end=prefix_end,
                 visible_rows=[j for i, r in enumerate(rows) if r.self_len + r.tail_len
                               for j in range(i*n, (i+1)*n)]), prefix)
        return world, selfs, end - 1, prefix_end + tail_end - 1, (clocks[:, None] + offset).flatten()

    @torch.no_grad()
    def score_groups(self, pool, groups, *, commit=False, disable_self=False):
        """Batch known continuations, retaining one W/S prefix view per cut."""
        if not groups:
            return []
        if commit and (len(groups) != 1 or len(groups[0][0]) != 1):
            raise ValueError("only one main trajectory may commit its known continuation")
        m = self.model
        backend = "fast" if self.workspace else "reference"
        reads, sizes, rows, lengths = [], [], [], []
        prev, targets, deltas, active = [], [], [], []
        for siblings, continuation in groups:
            n = len(continuation)
            if not n or not siblings:
                raise ValueError("a score group needs siblings and a nonempty continuation")
            sizes.append(n * len(siblings))
            reads.append(self._world_reads(pool, siblings, n))
            for row in siblings:
                if not disable_self and row.self_len + row.tail_len:
                    active.extend(range(len(prev), len(prev) + n))
                prev.extend((row.last_world_id, *continuation[:-1]))
                targets.extend(continuation)
                deltas.extend((0 if row.last_g_clock is None else row.clock-row.last_g_clock, *([1] * (n-1))))
                rows.append(row)
                lengths.append(n)
        clocks = torch.cat([item[4] for item in reads])
        g = m.g_input(prev, torch.full_like(clocks, OutputMode.WORLD))
        buckets = distance_to_bucket_tensor(m.ints(deltas), validate_non_negative=False).long()
        slots = m.ints([r.state_slot for r in rows])
        top = torch.stack([r.self_top for r in rows])
        sources = ((top, m.ints([i for i, n in enumerate(lengths) for _ in range(n)]), m.ints(active)),)
        wp = torch.cat([item[2] for item in reads])
        sp = torch.cat([item[3] for item in reads])
        offsets = list(accumulate(lengths, initial=0))
        cu = torch.tensor(offsets, dtype=torch.long, device="cpu")
        final_states = []

        def attention(layer, g, i, path):
            is_self = path == "gs"
            x, q = layer.attention_query(g, sp if is_self else wp, path)
            pieces = [item[int(is_self)].reduce(layer, query, pool.keys[i], pool.values[i], item[4], path, backend)
                      for item, query in zip(reads, q.split(sizes))]
            return layer.attention_output(x, torch.cat(pieces), path)

        for i, layer in enumerate(m.layers):
            if active and self.c.enable_gs:
                g = g + attention(layer, g, i, "gs")
            g = g + attention(layer, g, i, "gw")
            if self.c.enable_gdn:
                x = layer.input_layernorm(g)
                q, k, v, rho, eta = layer.gdn.projections(x, buckets)
                initial = pool.states[i, slots]
                raw, final = independent_gdn(q, k, v, rho, eta, initial, cu,
                                             backend=backend, output_final_state=commit)
                g = layer.add_gdn(g, layer.gdn.output(x, raw))
                if commit:
                    final_states.append(final[0])
            g = layer.prediction_ffn(g, m.self_mod_norm, sources if active else ())
        # Use identical row counts for vocabulary GEMMs in every tile.
        h = m.final_norm(g)
        tile_count = (len(h) + 2047) // 2048
        tile = (len(h) + tile_count - 1) // tile_count
        padding = -len(h) % tile
        if padding:
            h = torch.nn.functional.pad(h, (0, 0, 0, padding))
            targets.extend([-100] * padding)
        stats = m.compute_head_stats(h, targets, token_chunk_size=tile, validate=False)
        nll = (stats[0] - stats[2])[:len(g)]
        if commit:
            row = rows[0]
            targets = groups[0][1]
            for i, final in enumerate(final_states):
                pool.states[i, row.state_slot].copy_(final)
            row.last_g_clock = row.clock + len(targets) - 1
            eos = targets[-1] == self.c.eos_token_id
            self.commit_world(pool, row, targets[:-1] if eos else targets)
            if eos:
                row.prev_id = targets[-1]
        return [part.reshape(len(siblings), len(tokens))
                for part, (siblings, tokens) in zip(nll.split(sizes), groups)]

    def world(self, pool, rows, targets, *, commit=False, disable_self=False):
        if not targets:
            return pool.states.new_empty((len(rows), 0))
        return self.score_groups(pool, [(rows, targets)], commit=commit, disable_self=disable_self)[0]

    def switch(self, row, to_self):
        row.prev_id = self.c.to_self_token_id if to_self else self.c.to_world_token_id
        row.mode = OutputMode.SELF if to_self else OutputMode.WORLD
        row.clock += 1
