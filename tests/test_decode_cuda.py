"""Indexed CUDA arithmetic and packed continuation parity."""

from dataclasses import replace

import pytest
import torch

from questra_core.config import QuestraConfig
from questra_core.buckets import distance_to_bucket_tensor
from questra_core.model import QuestraModel
from questra_core.ops.event_bias_attn import event_bias_attention
from questra_core.ops.gdn import l2_norm_fp32
from questra_sampling.engine import Engine
from questra_sampling.cache import Pool

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@requires_cuda
@torch.inference_mode()
def test_grouped_world_retains_bfloat16_probability_residual():
    from questra_sampling.kernels import Workspace

    config = QuestraConfig.tiny(num_hidden_layers=1, hidden_size=64, num_attention_heads=2,
                                num_key_value_heads=1, head_dim=64, compute_dtype="bfloat16")
    model = QuestraModel(config).cuda()
    workspace = Workspace(model)
    query = torch.zeros(1, 2, 64, device="cuda", dtype=torch.bfloat16)
    keys = torch.zeros(2, 1, 64, device="cuda", dtype=torch.bfloat16)
    values = torch.zeros_like(keys)
    query[..., 0] = 8
    keys[1, 0, 0] = -1  # Scores [0, -1] after the 1/sqrt(64) scaling.
    values[1] = 1
    births = model.ints([0, 1])
    desc = model.ints([[0, 2, 0, 0, 2, 0]]).int()
    groups = model.ints([[0] + [-1] * 31]).int()
    actual = workspace.attend(query, keys, values, (desc, births, groups, 2), 0, "ww")
    expected = event_bias_attention(query, keys, values, model.ints([2]), births,
                                    model.ints([2]), None, backend="fast")
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual[0, 0, 0].item() == 0.26953125


@pytest.mark.parametrize("kv_heads", [8, 16])
@requires_cuda
@torch.inference_mode()
def test_score_mod_broadcast_split_tails_shared_prefix_and_empty_rows(kv_heads):
    torch.manual_seed(581)
    c = QuestraConfig.tiny(num_hidden_layers=1, hidden_size=128, num_attention_heads=16,
                           num_key_value_heads=kv_heads, head_dim=128, compute_dtype="bfloat16")
    model = QuestraModel(c).cuda()
    model.layers[0].gs_event_bias.normal_(std=.7)
    engine = Engine(model, "fast")
    workspace = engine.workspace
    pool = Pool(model, 1, 8, 3, 8192, 4)
    pool.keys.normal_()
    pool.values.normal_()
    pool.births.copy_(torch.arange(pool.births.numel(), device="cuda"))
    rows = []
    lengths = [0, 1, 31, 32, 33, 65, 8192]
    for i, n in enumerate(lengths):
        row = pool.empty_row(0)
        row.self_len, row.tail_slot = max(n-2, 0), i
        row.tail_len = n-row.self_len
        row.clock = 8200 + 11*i + 100
        rows.append(row)
    indices, pos, packed = engine.prepare(pool, rows, True)
    assert indices.tolist() == list(range(1, len(rows)))
    assert pos.tolist() == [n-1 for n in lengths[1:]]
    q = torch.randn(len(indices), 16, 128, device="cuda", dtype=torch.bfloat16)
    for path, bias in (("ww", None), ("gs", model.layers[0].gs_event_bias)):
        out = workspace.attend(q, pool.keys[0], pool.values[0], packed, 0, path)
        for j, row in enumerate(rows[1:]):
            base, n, tail, t = pool.ranges(row, True)
            phys = model.ints([*range(base, base+n), *range(tail, tail+t)])
            birth = pool.births[phys]
            qi, ki, vi = q[j:j+1], pool.keys[0, phys], pool.values[0, phys]
            times = model.ints([row.clock]), birth, model.ints([n+t])
            expected = event_bias_attention(qi, ki, vi, *times, bias, backend="fast")
            oracle = event_bias_attention(qi.float(), ki.float(), vi.float(), *times, bias, backend="reference")
            torch.testing.assert_close(out[j:j+1].float(), expected.float(), atol=.016, rtol=.02)
            torch.testing.assert_close(out[j:j+1].float(), oracle, atol=.016, rtol=.02)


@requires_cuda
@torch.inference_mode()
def test_fla_non_symmetric_initial_state_bf16_rounding_and_decay():
    torch.manual_seed(893)
    c = QuestraConfig.tiny(num_hidden_layers=1, hidden_size=128, num_attention_heads=16,
                           num_key_value_heads=8, head_dim=128, compute_dtype="bfloat16")
    m = QuestraModel(c).cuda()
    m.layers[0].gdn.kappa.normal_()
    engine = Engine(m, "fast")
    block = m.layers[0].gdn
    x = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    state = torch.randn(3, 16, 128, 128, device="cuda")
    buckets = distance_to_bucket_tensor(m.ints([9, 10, 45])).long()
    got, post = engine.gdn(block, x, buckets, state)
    q = l2_norm_fp32(block.q_proj(x).reshape(3, 16, 128)).bfloat16().float()
    k = l2_norm_fp32(block.k_proj(x).reshape(3, 8, 128)).bfloat16().float().repeat_interleave(2, 1)
    v = block.v_proj(x).reshape(3, 8, 128).float().repeat_interleave(2, 1)
    eta = block.eta_proj(x).sigmoid()
    g = -block.A_log.exp() * torch.nn.functional.softplus(block.rho_proj(x) + block.kappa[:, buckets].T)
    old = state * g.exp()[..., None, None]
    residual = v - (old * k.unsqueeze(-2)).sum(-1)
    expected = old + (eta[..., None] * residual).unsqueeze(-1) * k.unsqueeze(-2)
    raw = (expected * q.unsqueeze(-2)).sum(-1).bfloat16()
    output = block.out_norm(raw).flatten(1).float() * (2 * block.out_gate_up(block.out_gate_down(x)).sigmoid())
    torch.testing.assert_close(post, expected, atol=2e-5, rtol=3e-5)
    torch.testing.assert_close(got.float(), output.bfloat16().float(), atol=.03, rtol=.02)


@pytest.mark.parametrize("batch", [8, 32])
@requires_cuda
@torch.inference_mode()
def test_shared_8k_single_vs_adaptive_split_timing(batch, record_property):
    """Compare the same prepared physical ranges and bias, excluding setup and JIT."""
    c = QuestraConfig.tiny(num_hidden_layers=1, hidden_size=128, num_attention_heads=16,
                           num_key_value_heads=8, head_dim=128, compute_dtype="bfloat16")
    model = QuestraModel(c).cuda()
    engine = Engine(model, "fast")
    pool = Pool(model, 1, 0, 8192, 0, 0)
    pool.keys.normal_()
    pool.values.normal_()
    pool.births.copy_(torch.arange(8192, device="cuda"))
    workspace = engine.workspace
    _, _, packed = workspace.prepare(
        [(0, 8192 - 117*i, 0, 0, 8200+i, i) for i in range(batch)], pool, False)
    q = torch.randn(batch, 16, 128, device="cuda", dtype=torch.bfloat16)
    outputs = []
    args = q, pool.keys[0], pool.values[0], packed, 0, "gw"
    for name, split in (("single", False), ("split", True)):
        outputs.append(workspace.attend(*args, split_world=split))
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            workspace.attend(*args, split_world=split)
        end.record()
        end.synchronize()
        record_property(name + "_ms", start.elapsed_time(end)/20)
    torch.testing.assert_close(outputs[0].float(), outputs[1].float(), atol=.016, rtol=.02)
    lengths = torch.arange(batch, device="cuda") * -117 + 8192
    times = torch.arange(batch, device="cuda") + 8200
    oracle = event_bias_attention(q, pool.keys[0], pool.values[0], times, pool.births, lengths,
                                  model.layers[0].gw_event_bias, backend="fast")
    torch.testing.assert_close(outputs[1].float(), oracle.float(), atol=.016, rtol=.02)


@torch.no_grad()
def test_different_cut_groups_match_incremental_scores_and_preserve_private_states():
    torch.manual_seed(83)
    c = QuestraConfig.tiny(num_hidden_layers=2, compute_dtype="float32")
    m = QuestraModel(c)
    for layer in m.layers:
        layer.gdn.alpha_gg.fill_(.7)
        layer.gs_gate_b.fill_(.4)
        layer.gw_event_bias.normal_(std=.7)
        layer.gs_event_bias.normal_(std=.7)
        layer.mod.up.weight.normal_(std=.2)
    engine = Engine(m, "reference")
    pool = Pool(m, 2, 2, 5, 2, 2)
    rows = [pool.empty_row(i) for i in range(2)]
    for row, tokens in zip(rows, ((1, 2, 3, 4, 5), (7, 8, 9))):
        engine.preencode_world(pool, row, tokens)
        engine.commit_world(pool, row, tokens[:2])
    baseline, other = rows
    engine.compute(pool, [baseline])
    engine.switch(baseline, True)
    engine.append_self(pool, [baseline], [6])
    engine.compute(pool, [baseline])
    engine.switch(baseline, False)
    sibling = replace(baseline, state_slot=2, tail_slot=0)
    pool.states[:, 2].copy_(pool.states[:, 0])
    engine.compute(pool, [sibling])
    engine.switch(sibling, True)
    engine.append_self(pool, [sibling], [7])
    engine.compute(pool, [sibling])
    engine.switch(sibling, False)
    groups = [([baseline, sibling], (3, 4, 5, c.eos_token_id)), ([other], (9,))]
    states = pool.states[:, :3].clone()
    clocks = [(r.clock, r.last_g_clock, r.world_len) for r in (baseline, sibling, other)]
    scores = engine.score_groups(pool, groups)
    torch.testing.assert_close(pool.states[:, :3], states, rtol=0, atol=0)
    assert clocks == [(r.clock, r.last_g_clock, r.world_len) for r in (baseline, sibling, other)]
    for (siblings, targets), packed in zip(groups, scores):
        for row, actual in zip(siblings, packed):
            oracle = replace(row, state_slot=3)
            pool.states[:, 3].copy_(pool.states[:, row.state_slot])
            expected = []
            for y in targets:
                h = engine.compute(pool, [oracle])
                doc, _, chosen, _, _ = m.compute_head_stats(h, (y,))
                expected.append(doc - chosen)
                if y != c.eos_token_id:
                    engine.commit_world(pool, oracle, (y,))
            torch.testing.assert_close(actual, torch.cat(expected), rtol=1e-5, atol=1e-5)
            engine.world(pool, [row], targets, commit=True)
            torch.testing.assert_close(pool.states[:, row.state_slot], pool.states[:, 3], rtol=1e-5, atol=2e-5)
            assert (row.clock, row.world_len, row.last_g_clock) == (oracle.clock, oracle.world_len, oracle.last_g_clock)
