"""Counter-based device draws, indexed recurrence and graph lifecycle."""
from dataclasses import replace
import math
import weakref

import pytest
import torch

from questra_core.buckets import distance_to_bucket_tensor
from questra_evaluation.c05.workloads import fixed_extreme
from questra_sampling import RolloutPolicy, rollout
from questra_sampling.cache import Pool
from questra_sampling.engine import Engine
from questra_sampling.sampler import coordinate_uniform, draw_self
from test_sampling_contract import opened_model


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@CUDA
def test_device_rng_and_fused_draw_match_cpu():
    import triton
    import triton.language as tl
    from questra_sampling.kernels import _coordinate_uniform, draw

    @triton.jit
    def probe(Seeds, Out, WIDTH: tl.constexpr):
        row = tl.program_id(0)
        t = tl.arange(0, WIDTH)
        u = _coordinate_uniform(tl.load(Seeds + row), t)
        tl.store(Out + row * WIDTH + t, u)

    seeds = torch.tensor([0, 1, 42, (1 << 63)-1, -1], dtype=torch.int64)
    device_seeds = seeds.cuda()
    result = torch.empty((len(seeds), 256), dtype=torch.float64, device="cuda")
    probe[(len(seeds),)](device_seeds, result, 256, enable_fp_fusion=False)
    expected = torch.tensor([[coordinate_uniform(s, t) for t in range(256)]
                             for s in seeds.tolist()], dtype=torch.float64)
    assert torch.equal(result.cpu(), expected)
    assert bool(((0 < result) & (result < 1)).all())

    rng = torch.Generator().manual_seed(385)
    logits = torch.randn((len(seeds), 151644), generator=rng)
    logits[0].fill_(1e20)
    logits[1, -1] = math.log(151643)
    logits[2, -1] = 40
    steps = torch.tensor([0, 90, 11, 9, 31], dtype=torch.int32)
    coords = expected.gather(1, torch.stack((2*steps, 2*steps+1), 1).long())
    ids, logq = draw_self(logits, coords)
    z = logits.cuda()
    ix, q = draw(z[:, :-1].contiguous(), z[:, -1].contiguous(), device_seeds, steps.cuda(),
                 torch.arange(len(seeds), device="cuda", dtype=torch.int32),
                 torch.full((len(seeds), 128), -1, device="cuda", dtype=torch.int32))
    assert torch.equal(ix.cpu(), ids)
    torch.testing.assert_close(q.cpu(), logq, atol=2e-6, rtol=0)


@CUDA
def test_indexed_gdn_ignores_padded_rows():
    from questra_sampling.kernels import indexed_recurrent

    torch.manual_seed(41)
    q, k, v = torch.randn(3, 4, 2, 16, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(4, 2, device="cuda")
    eta = torch.rand_like(g)
    state = torch.randn(6, 2, 16, 16, device="cuda")
    original = state.clone()
    slots = torch.tensor([4, -1, 0, -1], device="cuda", dtype=torch.int32)
    out = indexed_recurrent(q, k, v, g, eta, state, slots)
    assert torch.equal(state[1:4], original[1:4]) and torch.equal(state[5], original[5])
    assert torch.count_nonzero(out[1::2]) == 0
    for row, slot in ((0, 4), (2, 0)):
        old = g[row].exp()[:, None, None] * original[slot]
        key = k[row].float()
        error = v[row].float() - (old * key[:, None, :]).sum(-1)
        want = old + (eta[row, :, None] * error)[:, :, None] * key[:, None, :]
        torch.testing.assert_close(state[slot], want, atol=2e-6, rtol=2e-6)
        expected = (want * q[row, :, None, :].float()).sum(-1).bfloat16()
        torch.testing.assert_close(out[row], expected, atol=.016, rtol=.01)


def test_draw_self_handles_neg_inf_blocks_and_trailing_zero_mass():
    # 1. First 512-token block and exit are all -inf; only token 512 has finite mass.
    logits = torch.full((1, 1026), float("-inf"))
    logits[0, 512] = 0.0
    ix, logq = draw_self(logits, torch.tensor([[0.5, 0.5]], dtype=torch.float64))
    assert ix.tolist() == [512] and logq.tolist() == [0.0]

    # 2. Trailing zero-mass content token must never be picked even at u_content = 1 - 2^-53.
    logits6 = torch.tensor([[0.0] * 6 + [float("-inf"), float("-inf")]])
    u6 = torch.tensor([[coordinate_uniform(6284411425097370402, 0),
                        coordinate_uniform(6284411425097370402, 1)]], dtype=torch.float64)
    ix6, logq6 = draw_self(logits6, u6)
    assert ix6.tolist() == [5] and math.isfinite(logq6.item())



def test_exit_probability_with_large_common_offset():
    logits = torch.full((2, 3), 1e20)
    indices, logq = draw_self(logits, torch.tensor([[.25, .1], [.75, .9]], dtype=torch.float64))
    assert indices.tolist() == [2, 1]
    torch.testing.assert_close(logq, torch.full((2,), -math.log(3)))


def test_non_symmetric_recurrent_state_matches_core():
    m = opened_model()
    engine = Engine(m, "reference")
    block = m.layers[0].gdn
    c = m.config
    x = torch.randn(3, c.hidden_size)
    init = torch.randn(3, c.num_attention_heads, c.head_dim, c.head_dim)
    delta = m.ints([1, 9, 100])
    got, state = engine.gdn(block, x, distance_to_bucket_tensor(delta).long(), init)
    for i in range(3):
        value, last = block(x[i:i+1], delta[i:i+1], init[i], "reference")
        torch.testing.assert_close(value[0], got[i])
        torch.testing.assert_close(last, state[i])


def test_tiny_exit_probability_uses_independent_uniform_and_full_support_logq():
    p = 1e-9
    z = torch.tensor([[math.log(.25), math.log(.75), math.log(p)]]).expand(3, -1)
    u = torch.tensor([[p/2, .7], [2*p, .1], [2*p, .9]], dtype=torch.float64)
    ix, q = draw_self(z, u)
    assert ix.tolist() == [2, 0, 1]
    torch.testing.assert_close(q, z.log_softmax(-1)[torch.arange(3), ix])


@CUDA
def test_device_draw_zero_mass_and_rounding():
    from questra_sampling.kernels import draw
    z1 = torch.full((1, 1026), float("-inf"), device="cuda")
    z1[0, 512] = 0.0
    seeds1 = torch.tensor([42], dtype=torch.int64, device="cuda")
    steps0 = torch.zeros(1, dtype=torch.int32, device="cuda")
    slots0 = torch.zeros(1, dtype=torch.int32, device="cuda")
    scripts_empty = torch.full((1, 4), -1, dtype=torch.int32, device="cuda")
    ix1, q1 = draw(z1[:, :-1].contiguous(), z1[:, -1].contiguous(), seeds1, steps0, slots0, scripts_empty)
    assert ix1.tolist() == [512] and q1.tolist() == [0.0]

    for seed, vocab in ((6284411425097370402, 7), (3194229332107908718, 151643)):
        logits = torch.zeros((1, vocab + 1))
        logits[0, vocab - 1] = float("-inf")
        logits[0, vocab] = float("-inf")
        u = torch.tensor([[coordinate_uniform(seed, 0), coordinate_uniform(seed, 1)]], dtype=torch.float64)
        cpu_ix, cpu_q = draw_self(logits, u)
        zc = logits.cuda()
        gpu_ix, gpu_q = draw(zc[:, :-1].contiguous(), zc[:, -1].contiguous(),
                             torch.tensor([seed], dtype=torch.int64, device="cuda"),
                             steps0, slots0, scripts_empty)
        assert gpu_ix.cpu().tolist() == cpu_ix.tolist()
        assert torch.equal(gpu_q.cpu(), cpu_q)

@CUDA
@torch.no_grad()
def test_fast_gdn_rounding():
    fp32_m = opened_model(hidden_size=16, num_attention_heads=2,
                          num_key_value_heads=1, head_dim=16, compute_dtype="float32").cuda()
    engine = Engine(fp32_m, "fast")
    blk = fp32_m.layers[0].gdn
    with torch.no_grad():
        for proj in (blk.q_proj, blk.k_proj, blk.v_proj, blk.rho_proj, blk.eta_proj):
            proj.weight.zero_()
            if proj.bias is not None:
                proj.bias.zero_()
        blk.q_proj.weight[0, 0] = 1.0
        blk.q_proj.weight[16, 0] = 1.0
        blk.k_proj.weight[0, 0] = 1.0
        blk.v_proj.weight[0, 0] = 1.0
        blk.kappa.fill_(-100.0)
    x_in = torch.zeros((1, 16), device="cuda", dtype=torch.float32)
    x_in[0, 0] = 1.003
    init0 = torch.zeros((1, 2, 16, 16), device="cuda", dtype=torch.float32)
    bkt = torch.zeros(1, device="cuda", dtype=torch.long)
    _, m3_state = engine.gdn(blk, x_in, bkt, init0)
    _, core_state = blk(x_in, bkt, init0[0], "fast")
    torch.testing.assert_close(m3_state[0], core_state, atol=1e-6, rtol=0)


@CUDA
def test_graph_and_eager_refill_match_after_pool_reallocation(monkeypatch):
    model = opened_model(compute_dtype="bfloat16", head_dim=16).cuda()
    pools = []
    allocate = Pool.__init__

    def observe(pool, *args, **kwargs):
        allocate(pool, *args, **kwargs)
        pools.append(weakref.ref(pool))

    monkeypatch.setattr(Pool, "__init__", observe)
    for size in (8, 40):
        row, actions = fixed_extreme("A", K=3, M_max=4, S_win_max=16, world_tokens=size, boundaries=2)
        policy = RolloutPolicy("v", 3, 4, 16, 42, max_active=2, prescribed=actions)
        actual = rollout(model, [row], "branched", policy)
        expected = rollout(model, [row], "branched", replace(policy, decode_cuda_graph=False))
        assert actual.decode_graph_replays > 0 and not expected.decode_graph_replays
        assert actual.windows == expected.windows
        assert all(ref() is None for ref in pools)


@CUDA
def test_full_heads_graph_refill_and_release():
    model = opened_model(hidden_size=128, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
        compute_dtype="bfloat16", plain_vocab_size=151643, v_doc_size=151669, vocab_size=151936).cuda()
    with torch.no_grad():
        model.b_to_self.fill_(100)
        model.b_to_world.fill_(math.log(151643) - 3)
    rows = [dict(document_id=name, window_id=name, is_doc_end=True,
                 units=[(1, i + 2, 3) for i in range(13)]) for name in "abcd"]
    for cap in (32, 3):
        policy = RolloutPolicy(
            "v", 4, 64, 1024, 1056, max_active=cap, decode_cuda_graph=False
        )
        eager = rollout(model, rows, "branched", policy)
        graph = rollout(model, rows, "branched",
                        replace(policy, decode_cuda_graph=True))
        assert eager.decode_graph_replays == 0
        assert graph.decode_graph_replays > 0
        assert sum(len(b.candidates) for w in eager.windows
                   for b in w.boundaries) == 192
        assert graph.windows == eager.windows
