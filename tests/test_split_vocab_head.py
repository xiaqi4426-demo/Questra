import pytest
import torch
from questra_core.ops.split_vocab_head import (
    SplitVocabHeadStats, split_vocab_head_stats, world_vdoc_nll, self_vself_nll, start_prob_from_stats,
)


def explicit(h, el, es, ba, bb, targets, plain, dtype=None):
    dtype = dtype or h.dtype
    hc = h.to(dtype)
    z = (hc @ el.to(dtype).T).float()
    a = (hc @ es.to(dtype)[0]).float() + ba.float()
    b = (hc @ es.to(dtype)[1]).float() + bb.float()
    # -100 uses a safe index then an explicit zero, never negative gather.
    all_z = torch.cat((z,a[:,None],b[:,None]),dim=-1)
    y = all_z.gather(1,targets.clamp(min=0)[:,None]).squeeze(1)
    y = torch.where(targets == -100, 0, y)
    return z.logsumexp(-1),z[:,:plain].logsumexp(-1),y,a,b


def inputs(n=5,vocab=7,d=3,dtype=torch.float64):
    generator = torch.Generator().manual_seed(72)
    return [torch.randn(shape,generator=generator,dtype=dtype).mul_(0.3).requires_grad_()
            for shape in ((n,d),(vocab,d),(2,d),(),())]


def test_arbitrary_five_output_gradients_and_finite_differences():
    xs = inputs()
    targets = torch.tensor([1,5,7,8,-100])
    weights = [torch.randn(5,generator=torch.Generator().manual_seed(121+i)) for i in range(5)]
    def objective(values):
        stats = split_vocab_head_stats(*values,targets,chunk_size=2,plain_vocab_size=4)
        return sum((s*w).sum() for s,w in zip(stats,weights))
    analytical = torch.autograd.grad(objective(xs),xs)
    reference = torch.autograd.grad(sum((s*w).sum() for s,w in zip(explicit(*xs,targets,4),weights)),xs)
    for actual,expected in zip(analytical,reference):
        torch.testing.assert_close(actual,expected,atol=5e-7,rtol=5e-6)
    # Outputs are contractually FP32 even with FP64 inputs. A 2e-3 central step
    # avoids testing FP32 quantization noise rather than the mathematical gradient.
    eps = 2e-3
    for pi,x in enumerate(xs):
        for i in range(x.numel()):
            plus,minus = [z.detach().clone() for z in xs],[z.detach().clone() for z in xs]
            plus[pi].view(-1)[i] += eps
            minus[pi].view(-1)[i] -= eps
            numerical = (objective(plus).double()-objective(minus).double())/(2*eps)
            torch.testing.assert_close(analytical[pi].view(-1)[i],numerical,atol=5e-4,rtol=3e-3)


def test_plain_independent_maximum_and_exact_gradient_exclusions():
    h = torch.ones(2,2,requires_grad=True)
    el = torch.tensor([[0.,0.],[0.1,0.2],[500.,500.]],requires_grad=True)
    es = torch.zeros(2,2,requires_grad=True)
    ba,bb = torch.tensor(0.,requires_grad=True),torch.tensor(0.,requires_grad=True)
    stats = split_vocab_head_stats(h,el,es,ba,bb,torch.tensor([0,1]),plain_vocab_size=2,chunk_size=2)
    torch.testing.assert_close(stats[1],torch.logsumexp(h@el[:2].T,-1))
    world,count = world_vdoc_nll(stats)
    assert count == 2
    grads = torch.autograd.grad(world,(ba,bb),retain_graph=True,allow_unused=True)
    assert grads == (None,None)
    self_loss,count = self_vself_nll(stats)
    ga,ge = torch.autograd.grad(self_loss,(ba,el),allow_unused=True)
    assert ga is None and torch.equal(ge[2:],torch.zeros_like(ge[2:]))
    assert torch.isfinite(stats[1]).all()
    torch.testing.assert_close(start_prob_from_stats(stats),torch.sigmoid(stats[3]-stats[0]))


@pytest.mark.parametrize('dtype', [None,torch.bfloat16])
def test_real_vocab_chunked_forward_backward(dtype):
    xs = inputs(n=4,vocab=151669,d=4,dtype=torch.float32)
    with torch.no_grad():
        xs[3].fill_(0.0001)
        xs[4].fill_(0.0002)
    target = torch.tensor([151642,151668,151669,151670])
    stats = split_vocab_head_stats(*xs,target,chunk_size=128,compute_dtype=dtype)
    expected = explicit(*xs,target,151643,dtype)
    for actual,ref in zip(stats,expected):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual,ref,atol=3e-5,rtol=2e-6)
    weights = [torch.tensor([0.7,-0.5,0.2,-0.4])*(i+1) for i in range(5)]
    gradients = torch.autograd.grad(sum((s*w).sum() for s,w in zip(stats,weights)),xs)
    # FP32 derivative of the rounded GEMM compute view (FP32 accumulation).
    hc = xs[0].detach().to(dtype or torch.float32).float().requires_grad_()
    ec = xs[1].detach().to(dtype or torch.float32).float().requires_grad_()
    sc = xs[2].detach().to(dtype or torch.float32).float().requires_grad_()
    z = (xs[0].detach().to(dtype or torch.float32) @ xs[1].detach().to(dtype or torch.float32).T).float()
    smooth_z = hc @ ec.T
    z = smooth_z + (z-smooth_z).detach()
    za0 = (hc@sc[0]); zb0 = (hc@sc[1])
    za = za0 + ((xs[0].detach().to(dtype or torch.float32)@xs[2].detach().to(dtype or torch.float32)[0]).float()-za0).detach()+xs[3]
    zb = zb0 + ((xs[0].detach().to(dtype or torch.float32)@xs[2].detach().to(dtype or torch.float32)[1]).float()-zb0).detach()+xs[4]
    zy = torch.cat((z,za[:,None],zb[:,None]),dim=1).gather(1,target[:,None]).squeeze(1)
    refstats = (z.logsumexp(-1),z[:,:151643].logsumexp(-1),zy,za,zb)
    refs = torch.autograd.grad(sum((s*w).sum() for s,w in zip(refstats,weights)),(hc,ec,sc,xs[3],xs[4]))
    for actual,ref in zip(gradients,refs):
        torch.testing.assert_close(actual,ref,atol=5e-5,rtol=2e-4)
    if dtype is not None:
        projected = (xs[0].to(dtype)@xs[2].to(dtype)[0]).float()
        torch.testing.assert_close(stats[3]-projected,xs[3].expand(4),atol=2e-8,rtol=1e-4)


def test_empty_unused_outputs_ignore_and_invalid_targets():
    xs = inputs(n=0)
    stats = split_vocab_head_stats(*xs,torch.empty(0,dtype=torch.int64),plain_vocab_size=4)
    assert all(s.shape == (0,) and s.dtype == torch.float32 for s in stats)
    sum(s.sum() for s in stats).backward()
    assert all(x.grad is None for x in xs[1:])
    assert xs[0].grad.shape == xs[0].shape
    xs = inputs(n=1)
    stats = SplitVocabHeadStats.apply(*xs,torch.tensor([-100]),2,None,7)
    assert stats[2].item() == 0
    stats[3].sum().backward()  # other output gradients are None
    assert xs[4].grad is xs[1].grad is None
    for y in (-1,9,100):
        with pytest.raises(ValueError):
            split_vocab_head_stats(*xs,torch.tensor([y]),plain_vocab_size=4)
    for p in (0,8):
        with pytest.raises(ValueError):
            split_vocab_head_stats(*xs,torch.tensor([0]),plain_vocab_size=p)
    stats = split_vocab_head_stats(*inputs(n=2),torch.tensor([0,-100]),plain_vocab_size=4)
    loss,count = world_vdoc_nll(stats,torch.tensor([False,False]))
    assert loss == 0 and count == 0
    xs = inputs(n=2)
    stats = split_vocab_head_stats(*xs, [7, 8], plain_vocab_size=4)
    mask = torch.zeros(2, dtype=torch.bool)
    (world_vdoc_nll(stats, mask)[0] + self_vself_nll(stats, mask)[0]).backward()
    assert all(x.grad is None for x in xs)


def test_explicit_compute_view_survives_outer_autocast():
    xs = inputs(n=3,dtype=torch.float32)
    targets = torch.tensor([2,7,8])
    plain = split_vocab_head_stats(*xs,targets,chunk_size=2,plain_vocab_size=4)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        under_autocast = split_vocab_head_stats(*xs,targets,chunk_size=2,plain_vocab_size=4)
    for a,b in zip(plain,under_autocast):
        torch.testing.assert_close(a,b,atol=0,rtol=0)
    grads = torch.autograd.grad(sum(s.sum() for s in plain),xs)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        cast_grads = torch.autograd.grad(sum(s.sum() for s in under_autocast),xs)
    for a,b in zip(grads,cast_grads):
        torch.testing.assert_close(a,b,atol=0,rtol=0)

@pytest.mark.parametrize("token_chunk", [1, 3, 5])
def test_shared_hidden_rows_with_multiple_targets_across_both_tile_axes(token_chunk):
    xs = inputs(n=7, vocab=9, d=4)
    rows = torch.tensor([6, 2, 0, 2, 0, 6, 3, 5, 2, 0])
    ids = torch.tensor([0, 4, 9, 4, 10, 8, -100, 2, 7, 3])
    stats = split_vocab_head_stats(*xs, ids, chunk_size=3, plain_vocab_size=5,
                                   target_rows=rows, token_chunk_size=token_chunk)
    ref = list(explicit(*xs, torch.zeros(7, dtype=torch.long), 5))
    ref[2] = explicit(xs[0][rows], *xs[1:], ids, 5)[2]
    dy = [torch.linspace(-0.5, 1.2, len(out)) for out in stats]
    for got, want in zip(stats, ref):
        torch.testing.assert_close(got, want)
    for got, want in zip(torch.autograd.grad(stats, xs, dy), torch.autograd.grad(ref, xs, dy)):
        torch.testing.assert_close(got, want, rtol=2e-5, atol=3e-7)


def test_unused_and_executed_zero_have_distinct_hooks_and_gradients():
    xs = inputs(n=4)
    seen = []
    for i, x in enumerate(xs):
        x.register_hook(lambda grad, i=i: seen.append(i))
    stats = split_vocab_head_stats(*xs, [0, 3, 6], target_rows=[3, 1, 1],
                                   chunk_size=2, token_chunk_size=2, plain_vocab_size=4)
    (stats[2].sum() * 0).backward()
    assert set(seen) == {0, 1}
    assert xs[1].grad is not None and xs[1].grad.count_nonzero() == 0
    assert all(p.grad is None for p in xs[2:])
