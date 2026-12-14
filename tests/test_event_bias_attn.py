import ast
import importlib.util
from pathlib import Path
import pytest
import torch
from questra_core.ops.event_bias_attn import event_bias_attention
from questra_core.buckets import distance_to_bucket_int


requires_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
    reason="requires CUDA + Triton",
)


def explicit(q,k,v,qc,kc,end,bias,scale):
    heads = []
    for i in range(q.shape[0]):
        row = []
        for h in range(q.shape[1]):
            kh = h // (q.shape[1]//k.shape[1])
            if not end[i]:
                row.append(q[i,h]*0 + (k.sum()+v.sum()+bias.sum() if bias is not None else k.sum()+v.sum())*0)
                continue
            count = int(end[i])
            score = (k[:count,kh].float()@q[i,h].float())*scale
            if bias is not None:
                ids = [distance_to_bucket_int(int(qc[i]-kc[j])) for j in range(count)]
                score = score + bias[h,ids]
            row.append(torch.softmax(score,dim=0)@v[:count,kh].float())
        heads.append(torch.stack(row))
    return torch.stack(heads).to(q.dtype)


def sample():
    torch.manual_seed(92)
    q = torch.randn(5,4,6,requires_grad=True)
    k = torch.randn(7,2,6,requires_grad=True)
    v = torch.randn(7,2,6,requires_grad=True)
    bias = (torch.sin(torch.arange(240).reshape(4,60).float())*0.3).requires_grad_()
    qc = torch.tensor([0,7,8,55109,100000])
    kc = torch.tensor([0,1,2,3,4,5,6])
    end = torch.tensor([0,2,4,6,7])
    return q,k,v,qc,kc,end,bias


def test_staircase_buckets_and_gqa_sum():
    q,k,v,qc,kc,end,bias = sample()
    actual = event_bias_attention(q,k,v,qc,kc,end,bias,sm_scale=0.4,backend='reference')
    expected = explicit(q,k,v,qc,kc,end,bias,0.4)
    torch.testing.assert_close(actual,expected,atol=3e-7,rtol=2e-6)
    grad = torch.randn_like(actual)
    ag = torch.autograd.grad(actual,(q,k,v,bias),grad,retain_graph=True)
    eg = torch.autograd.grad(expected,(q,k,v,bias),grad)
    for a,e in zip(ag,eg):
        torch.testing.assert_close(a,e,atol=4e-7,rtol=4e-6)
    assert torch.count_nonzero(actual[0]) == torch.count_nonzero(ag[0][0]) == 0
    # Independent Q heads differentiated separately sum into each shared KV head.
    per_k,per_v = torch.zeros_like(k),torch.zeros_like(v)
    for h in range(4):
        kh = h//2
        one = event_bias_attention(q[:,h:h+1],k[:,kh:kh+1],v[:,kh:kh+1],qc,kc,end,bias[h:h+1],sm_scale=0.4)
        dk,dv = torch.autograd.grad(one,(k,v),grad[:,h:h+1])
        per_k += dk
        per_v += dv
    torch.testing.assert_close(ag[1],per_k,atol=4e-7,rtol=3e-6)
    torch.testing.assert_close(ag[2],per_v,atol=4e-7,rtol=3e-6)
    torch.testing.assert_close(ag[3].sum(-1),torch.zeros(4),atol=8e-7,rtol=0)


def test_empty_rows_only_loss_and_all_empty_have_zero_contribution():
    for all_empty in (False,True):
        q,k,v,qc,kc,end,bias = sample()
        if all_empty:
            end.zero_()
        out = event_bias_attention(q,k,v,qc,kc,end,bias)
        loss = out.sum() if all_empty else out[0].sum()
        grads = torch.autograd.grad(loss,(q,k,v,bias))
        assert all(torch.isfinite(g).all() and torch.count_nonzero(g) == 0 for g in grads)
        assert torch.count_nonzero(out[0]) == 0


def test_rectangular_ww_incremental_prefix():
    q,k,v,_,kc,_,_ = sample()
    q = q[:2]
    qc,end = torch.tensor([5,6]),torch.tensor([6,7])
    out = event_bias_attention(q,k,v,qc,kc,end,None,causal_ww=True)
    expected = explicit(q,k,v,qc,kc,end,None,6**-0.5)
    torch.testing.assert_close(out,expected,atol=3e-7,rtol=3e-6)


@torch.no_grad()
def test_reference_extra_queries_match_key_sized_batches():
    generator = torch.Generator().manual_seed(92)
    q = torch.randn(8, 16, 128, generator=generator)
    k, v = (torch.randn(5, 8, 128, generator=generator) for _ in range(2))
    clocks = torch.arange(5)
    ends = torch.tensor([1, 2, 2, 2, 2, 2, 3, 4])
    actual = event_bias_attention(q, k, v, ends - 1, clocks, ends, None, backend="reference")
    expected = torch.cat([
        event_bias_attention(qb, k, v, eb - 1, clocks, eb, None, backend="reference")
        for qb, eb in zip(q.split(5), ends.split(5))
    ])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_packed_sequences_and_negative_distance_validation():
    q,k,v,qc,kc,end,bias = sample()
    qc = torch.tensor([8,9,2,3,4]); kc = torch.tensor([0,1,2,0,1,2,3])
    end = torch.tensor([2,3,0,3,4])
    qr,kr = torch.tensor([0,2,5]),torch.tensor([0,3,7])
    actual = event_bias_attention(q,k,v,qc,kc,end,bias,q_cu_seqlens=qr,k_cu_seqlens=kr)
    expected = torch.cat([event_bias_attention(q[:2],k[:3],v[:3],qc[:2],kc[:3],end[:2],bias),
                          event_bias_attention(q[2:],k[3:],v[3:],qc[2:],kc[3:],end[2:],bias)])
    torch.testing.assert_close(actual,expected)
    with pytest.raises(ValueError,match='negative event distance'):
        event_bias_attention(q,k,v,torch.zeros(5,dtype=torch.int64),kc,torch.ones(5,dtype=torch.int64)*2,bias)
    with pytest.raises(ValueError):
        event_bias_attention(q,k,v,qc,kc,torch.ones(5,dtype=torch.int64)*8,bias)


def test_triton_syntax_and_three_kernel_interface_without_cuda():
    from questra_core.ops import event_bias_attn_triton as module
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    functions = {node.name for node in ast.walk(tree) if isinstance(node,ast.FunctionDef)}
    assert {'_distance_bucket','_forward','_backward_q','_backward_kv','_backward_bias'} <= functions
    assert module.NUM_BUCKETS == 60 and module.SATURATION_DISTANCE == 55109
    assert module.BUCKET_C1 == 1.1892071962356567
    assert module.BUCKET_C2 == 1.4142136573791504
    assert module.BUCKET_C3 == 1.6817928552627563
    assert '(na, h, 60)' in source and 'original_o' in source
    assert 'NA: tl.constexpr' not in source
    if not torch.cuda.is_available():
        q,k,v,qc,kc,end,bias = sample()
        with pytest.raises(RuntimeError,match='CUDA \\+ triton'):
            event_bias_attention(q,k,v,qc,kc,end,bias,backend='fast')


def test_sm90_width128_launch_config():
    from questra_core.ops.event_bias_attn_triton import _launch_config

    assert _launch_config((9, 0), torch.bfloat16, bd=128, h=16, hk=8) == (64, 3, 2)
    assert _launch_config((9, 0), torch.float32, bd=128, h=16, hk=8) == (32, 1, 1)


def test_distance_edges_and_empty_key_stream():
    q = torch.ones(9,2,3,requires_grad=True)
    k,v = torch.ones(1,1,3,requires_grad=True),torch.randn(1,1,3,requires_grad=True)
    qc = torch.tensor([0,1,7,8,9,10,55108,55109,65536])
    bias = torch.arange(120,dtype=torch.float32).reshape(2,60).requires_grad_()
    out = event_bias_attention(q,k,v,qc,torch.tensor([0]),torch.ones(9,dtype=torch.int64),bias)
    torch.testing.assert_close(out,v.expand(9,2,3))
    with pytest.raises(ValueError,match='negative event distance'):
        event_bias_attention(q,k,v,torch.zeros(9,dtype=torch.int64),torch.tensor([1]),
                             torch.ones(9,dtype=torch.int64),None)
    empty = event_bias_attention(q,k[:0],v[:0],qc,torch.empty(0,dtype=torch.int64),
                                 torch.zeros(9,dtype=torch.int64),bias)
    grads = torch.autograd.grad(empty.sum(),(q,k,v,bias))
    assert all(torch.count_nonzero(g) == 0 for g in grads)


@requires_triton
def test_optional_cuda_fast_forward_and_three_kernel_backward():
    q,k,v,qc,kc,end,bias = sample()
    q,k,v,bias = [x.detach().cuda().requires_grad_() for x in (q,k,v,bias)]
    qc,kc,end = qc.cuda(),kc.cuda(),end.cuda()
    # Also cover all-empty and no-bias rectangular calls on CUDA.
    for table,ends in ((bias,end),(None,end),(bias,torch.zeros_like(end))):
        args = (q,k,v,qc,kc,ends,table)
        fast = event_bias_attention(*args,backend='fast',sm_scale=0.4)
        ref = event_bias_attention(*args,backend='reference',sm_scale=0.4)
        torch.testing.assert_close(fast,ref,atol=2e-5,rtol=2e-5)
        params = (q,k,v,bias) if table is not None else (q,k,v)
        weights = torch.randn_like(fast)
        fg = torch.autograd.grad(fast,params,weights)
        rg = torch.autograd.grad(ref,params,weights)
        for actual,expected in zip(fg,rg):
            torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-4)


def test_reference_fp32_reduction_under_outer_autocast():
    args = sample()
    plain = event_bias_attention(*args,backend='reference')
    with torch.autocast('cpu',dtype=torch.bfloat16):
        cast = event_bias_attention(*args,backend='reference')
    torch.testing.assert_close(plain,cast,atol=0,rtol=0)


@requires_triton
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
@pytest.mark.parametrize("packed",[False,True])
@pytest.mark.parametrize("strided",[False,True])
def test_cuda_production_gqa_width128_packed_stride(dtype,packed,strided):
    generator=torch.Generator(device="cuda").manual_seed(182)
    def tensor(n,h):
        shape=(n*2,h,256) if strided else (n,h,128)
        x=torch.randn(shape,device="cuda",dtype=dtype,generator=generator)*.3
        if strided: x=x[::2,:,::2]
        return x.requires_grad_()
    q,k,v=tensor(7,16),tensor(9,8),tensor(9,8)
    assert q.is_contiguous()!=strided
    bias=(torch.randn(16,60,device="cuda",generator=generator)*.3).requires_grad_()
    qc=torch.tensor([0,3,8,0,2,7,9] if packed else [0,1,7,8,9,55109,60000],device="cuda")
    kc=torch.tensor([0,1,2,3,0,1,2,3,4] if packed else list(range(9)),device="cuda")
    ends=torch.tensor([0,2,4,0,2,4,5] if packed else [0,1,3,4,7,8,9],device="cuda")
    kwargs=(dict(q_cu_seqlens=torch.tensor([0,3,7],device="cuda"),
                 k_cu_seqlens=torch.tensor([0,4,9],device="cuda")) if packed else {})
    args=(q,k,v,qc,kc,ends,bias)
    fast=event_bias_attention(*args,backend="fast",**kwargs)
    ref=event_bias_attention(*args,backend="reference",**kwargs)
    tolerance=2e-3 if dtype==torch.bfloat16 else 3e-5
    torch.testing.assert_close(fast,ref,atol=tolerance,rtol=tolerance)
    weights=torch.randn(fast.shape,device="cuda",dtype=dtype,generator=generator)
    fg=torch.autograd.grad(fast,(q,k,v,bias),weights)
    rg=torch.autograd.grad(ref,(q,k,v,bias),weights)
    for a,b in zip(fg,rg):
        torch.testing.assert_close(a,b,atol=tolerance*4,rtol=tolerance*4)


@requires_triton
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_cuda_shared_prefix_independent_dk_dv_sum(dtype):
    torch.manual_seed(209)
    q=(torch.randn(6,16,128,device="cuda",dtype=dtype)*.2).requires_grad_()
    k=(torch.randn(9,8,128,device="cuda",dtype=dtype)*.2).requires_grad_()
    v=(torch.randn_like(k)*.2).requires_grad_()
    qc=torch.arange(9,15,device="cuda")
    kc=torch.arange(9,device="cuda")
    ends=torch.full((6,),9,device="cuda",dtype=torch.long)
    weights=torch.randn_like(q)
    combined=event_bias_attention(q,k,v,qc,kc,ends,None,backend="fast")
    dk,dv=torch.autograd.grad(combined,(k,v),weights)
    independent_k,independent_v=[],[]
    for start in (0,3):
        ki=k.detach().clone().requires_grad_()
        vi=v.detach().clone().requires_grad_()
        args=(q[start:start+3],ki,vi,qc[start:start+3],kc,ends[start:start+3],None)
        fast=event_bias_attention(*args,backend="fast")
        ref=event_bias_attention(*args,backend="reference")
        fg=torch.autograd.grad(fast,(ki,vi),weights[start:start+3])
        rg=torch.autograd.grad(ref,(ki,vi),weights[start:start+3])
        for a,b in zip(fg,rg):
            torch.testing.assert_close(a,b,atol=.008 if dtype==torch.bfloat16 else 3e-5,rtol=.01)
        independent_k.append(fg[0].float()); independent_v.append(fg[1].float())
    tolerance=.008 if dtype==torch.bfloat16 else 3e-5
    torch.testing.assert_close(dk.float(),sum(independent_k),atol=tolerance,rtol=.01)
    torch.testing.assert_close(dv.float(),sum(independent_v),atol=tolerance,rtol=.01)


@pytest.mark.parametrize("device,backend", [
    ("cpu", "reference"), pytest.param("cuda", "fast", marks=requires_triton),
])
@pytest.mark.parametrize("shared", [True, False])
def test_branch_intervals_against_independent_sequences(device, backend, shared):
    gen = torch.Generator(device=device).manual_seed(438)

    def rand(*shape):
        return (torch.randn(*shape, device=device, generator=gen) * .3).requires_grad_()

    def ints(values):
        return torch.tensor(values, device=device, dtype=torch.int64)

    # A sibling with no Q owns an entire private K block. The first segment
    # has only prefix S, and the last has Q but no private S.
    qptr = [0, 5, 5, 71, 78]
    kptr = [0, 0, 67, 101, 101]
    cuts = [0, 12, 37, 75]
    shifts = [3, 0, -7, -60]
    nk = 75 if shared else kptr[-1]
    q, k, v, bias = rand(78, 4, 16), rand(nk, 2, 16), rand(nk, 2, 16), rand(4, 60)
    qc = torch.arange(78, device=device) % 9 + 111
    kc = torch.arange(nk, device=device)
    if shared:
        # Most distances are small on the right of the cut. Shifting clocks
        # on the left too would also change their bias buckets.
        kc = kc + 35
        ends = torch.cat([ints([0, 1, 31, 65, 75]), (torch.arange(66, device=device) + 10),
                          ints([75, 65, 33, 3, 2, 1, 0])])
        packed = dict(q_cu_seqlens=ints(qptr), k_seq_shared=True,
                      seq_k_clock_cut=ints(cuts), seq_k_clock_offset=ints(shifts))
        params = (q, k, v, bias)
    else:
        pk, pv = rand(70, 2, 16), rand(70, 2, 16)
        pc = torch.arange(70, device=device)
        pe = torch.arange(78, device=device) % 71
        ends = torch.cat([ints([0] * 5), torch.arange(66, device=device) % 35, ints([0] * 7)])
        packed = dict(q_cu_seqlens=ints(qptr), k_cu_seqlens=ints(kptr), prefix_k=pk, prefix_v=pv,
                      prefix_k_clock=pc, prefix_visible_end=pe)
        params = (q, k, v, bias, pk, pv)
    actual = event_bias_attention(q, k, v, qc, kc, ends, bias, backend=backend, **packed)
    parts = []
    for seq, (a, b) in enumerate(zip(qptr, qptr[1:])):
        c, d = (0, nk) if shared else kptr[seq:seq + 2]
        if a == b:
            continue
        if shared:
            clocks = torch.cat((kc[:cuts[seq]], kc[cuts[seq]:] + shifts[seq]))
            prefix = {}
        else:
            clocks = kc[c:d]
            prefix = dict(prefix_k=pk, prefix_v=pv, prefix_k_clock=pc, prefix_visible_end=pe[a:b])
        parts.append(event_bias_attention(q[a:b], k[c:d], v[c:d], qc[a:b], clocks, ends[a:b],
                                          bias, backend="reference", **prefix))
    expected = torch.cat(parts)
    dy = torch.randn(actual.shape, device=device, generator=gen)
    ag = torch.autograd.grad(actual, params, dy)
    eg = torch.autograd.grad(expected, params, dy)
    for a, e in zip((actual, *ag), (expected, *eg)):
        torch.testing.assert_close(a, e, atol=3e-5, rtol=1e-4)
    if not shared:
        assert ag[1][:67].count_nonzero() == ag[2][:67].count_nonzero() == 0


def test_effective_clock_validation_respects_cut():
    q = torch.ones(1, 1, 4)
    k = q.expand(2, -1, -1)
    args = q, k, k, torch.tensor([3]), torch.tensor([1, 5]), torch.tensor([2]), None
    kwargs = dict(k_seq_shared=True, q_cu_seqlens=torch.tensor([0, 1]), seq_k_clock_offset=torch.tensor([-3]))
    # The early key at clock 1 stays at 1. Only clock 5 moves back to 2.
    torch.testing.assert_close(event_bias_attention(*args, **kwargs, seq_k_clock_cut=torch.tensor([1])), q)
    with pytest.raises(ValueError, match="clock cut"):
        event_bias_attention(*args, **kwargs, seq_k_clock_cut=torch.tensor([3]))
    with pytest.raises(ValueError, match="negative event distance"):
        event_bias_attention(*args, **kwargs, seq_k_clock_cut=torch.tensor([2]))


def test_query_tiles_skip_invisible_siblings_and_nonmonotone_shared_ends():
    from questra_core.ops.event_bias_attn_triton import _query_tiles, _shared_tile_order

    qcu = torch.tensor([0, 0, 5, 5, 7, 11])
    meta = torch.zeros(11, 7, dtype=torch.long)
    meta[:, 3] = torch.tensor([1] * 5 + [3] * 2 + [4] * 4)
    meta[:, 2] = torch.tensor([0] * 5 + [100] * 2 + [102] * 4)
    meta[:, 1] = torch.tensor([0] * 5 + [1, 2] + [0] * 4)
    meta[:, 4] = torch.tensor([0, 1, 2, 3, 8, 1, 2, 6, 7, 1, 0])
    tiles, ptr = _query_tiles(meta, qcu, 4)
    assert ptr.tolist() == [0, 0, 2, 2, 3, 4]
    assert tiles[:4].tolist() == [[0, 4, 0, 3], [4, 5, 0, 8], [5, 7, 102, 2], [7, 11, 0, 7]]
    assert tiles[4:, 2:].count_nonzero() == 0
    order, first = _shared_tile_order(tiles[:, 3], 12, 4)
    for block, start in enumerate(first.tolist()):
        expected = {row for row, (_, _, _, end) in enumerate(tiles.tolist()) if end > block * 4}
        assert set(order[start:].tolist()) == expected


def test_prerounding_output_delta_loses_exact_constant_value_gradient():
    # Reproduce the kernel's high/low BF16 value mix on identical V. Even
    # before casting O to BF16 its rounding error breaks the O-dot-dO delta.
    weight = torch.tensor([1., 1 / 3])
    high = weight.bfloat16().float()
    low = (weight - high).bfloat16().float()
    original_o = (high.sum() + low.sum()) / weight.sum()  # both V and dO equal 1
    prob = weight / weight.sum()
    dp = torch.ones_like(prob)
    assert (prob * (dp - original_o)).abs().max() > 1e-7
    centered = dp[0] + (prob * (dp - dp[0])).sum() / prob.sum()
    assert (prob * (dp - centered)).count_nonzero() == 0


@requires_triton
def test_fast_score_gradients_cancel_on_single_key_constant_values_and_empty_reads():
    gen = torch.Generator(device="cuda").manual_seed(67)
    q, k, value = (torch.randn(*shape, generator=gen, device="cuda", dtype=torch.bfloat16).requires_grad_()
                   for shape in ((73, 4, 128), (9, 2, 128), (1, 2, 128)))
    bias = torch.randn(4, 60, device="cuda", generator=gen).requires_grad_()
    clock = torch.arange(73, device="cuda") + 9
    ends = torch.arange(73, device="cuda") % 10
    out = event_bias_attention(q, k, value.expand_as(k), clock, clock[:9] - 9, ends, bias, backend="fast")
    dy = torch.randn(q.shape, device="cuda", dtype=q.dtype, generator=gen)
    dq, dk, db = torch.autograd.grad(out, (q, k, bias), dy)
    assert out[ends == 0].count_nonzero() == 0
    assert dq.count_nonzero() == dk.count_nonzero() == db.count_nonzero() == 0


@requires_triton
def test_square_ww_dispatches_only_full_visibility_to_flash(monkeypatch):
    q = torch.randn(75, 4, 64, device="cuda", dtype=torch.bfloat16).requires_grad_()
    k, v = (torch.randn(75, 2, 64, device="cuda", dtype=q.dtype).requires_grad_() for _ in range(2))
    clocks = torch.arange(75, device=q.device)
    inputs = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
    if not torch.backends.cuda.can_use_flash_attention(torch.backends.cuda.SDPAParams(*inputs, None, 0., True, True)):
        pytest.skip("CUDA device does not support fused native causal GQA")
    calls = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def record(*args, **kwargs):
        calls.append(kwargs["is_causal"])
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", record)
    for regular in (True, False):
        end = clocks + 1 if regular else clocks
        args = (q, k, v, clocks, clocks, end, None)
        fast = event_bias_attention(*args, causal_ww=True, full_causal_ww=regular,
                                   validate=not regular, backend="fast")
        ref = event_bias_attention(*args, backend="reference")
        assert calls == [True]
        dy = torch.randn_like(fast)
        fg = torch.autograd.grad(fast, (q, k, v), dy)
        rg = torch.autograd.grad(ref, (q, k, v), dy)
        for actual, expected in zip((fast, *fg), (ref, *rg)):
            torch.testing.assert_close(actual, expected, atol=.025, rtol=.02)
