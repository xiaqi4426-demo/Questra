import importlib.util
import pytest
import torch
from questra_core.ops.gdn import gated_delta_net_recurrence as gdn, l2_norm_fp32, gdn_numerics_spec, segmented_gdn


requires_fla = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("triton") is None
    or importlib.util.find_spec("fla") is None, reason="requires CUDA + Triton + FLA",
)


def make_inputs(t=5,hq=4,hkv=2,k=12,v=16):
    generator = torch.Generator().manual_seed(90)
    return [x.requires_grad_() for x in (
        torch.randn(t,hq,k,generator=generator)*0.3,
        torch.randn(t,hkv,k,generator=generator)*0.3,
        torch.randn(t,hkv,v,generator=generator)*0.3,
        -torch.rand(t,hq,generator=generator)*0.2-0.01,
        torch.rand(t,hq,generator=generator)*0.5+0.1,
        torch.randn(hq,v,k,generator=generator)*0.2,
    )]


def test_l2_epsilon_and_non_square_asymmetric_state_update_order():
    tiny = torch.tensor([[1e-8,2e-8]],requires_grad=True)
    torch.testing.assert_close(l2_norm_fp32(tiny),tiny/torch.sqrt(tiny.square().sum(-1,keepdim=True)+1e-6))
    xs = make_inputs(t=1,hq=2,hkv=1)
    q,k,v,g,beta,state = xs
    qn,kn = l2_norm_fp32(q[0]),l2_norm_fp32(k[0]).repeat_interleave(2,dim=0)
    ve = v[0].repeat_interleave(2,dim=0)
    decayed = torch.exp(g[0])[:,None,None]*state
    identity = torch.eye(12)[None]
    erase = identity-beta[0,:,None,None]*kn[:,:,None]*kn[:,None,:]
    expected_state = decayed@erase+beta[0,:,None,None]*ve[:,:,None]*kn[:,None,:]
    expected_out = (expected_state@qn[:,:,None]).squeeze(-1)
    out,final = gdn(*xs[:5],initial_state=state,backend='reference')
    torch.testing.assert_close(out[0],expected_out,atol=1e-7,rtol=1e-6)
    torch.testing.assert_close(final,expected_state,atol=1e-7,rtol=1e-6)
    ko,kf = gdn(*xs[:5],initial_state=state.transpose(-1,-2),state_layout='k_first')
    torch.testing.assert_close(ko,out)
    torch.testing.assert_close(kf,final.transpose(-1,-2))
    assert final.shape == (2,16,12)
    _,no_final = gdn(*xs[:5],output_final_state=False)
    assert no_final is None


def test_eight_kv_sixteen_q_gradients_are_summed():
    xs = make_inputs(t=4,hq=16,hkv=8,k=3,v=5)
    out,final = gdn(*xs[:5],initial_state=xs[5])
    loss = out.square().sum()+final.square().sum()*0.2
    grads = torch.autograd.grad(loss,xs)
    q,k,v,g,beta,state = xs
    ke = k.detach().repeat_interleave(2,1).requires_grad_()
    ve = v.detach().repeat_interleave(2,1).requires_grad_()
    ref,ref_final = gdn(q,ke,ve,g,beta,initial_state=state)
    dk,dv = torch.autograd.grad(ref.square().sum()+ref_final.square().sum()*0.2,(ke,ve))
    torch.testing.assert_close(grads[1],dk.reshape(4,8,2,3).sum(2),atol=3e-7,rtol=2e-6)
    torch.testing.assert_close(grads[2],dv.reshape(4,8,2,5).sum(2),atol=3e-7,rtol=2e-6)


@pytest.mark.parametrize('t',[63,64,65,130])
@pytest.mark.parametrize('terminal_only',[False,True])
def test_chunk_and_split_state_late_only_loss_gradients(t,terminal_only):
    xs = make_inputs(t=t,hq=2,hkv=1,k=3,v=4)
    out,final = gdn(*xs[:5],initial_state=xs[5],backend='reference')
    chunk_out,chunk_final = gdn(*xs[:5],initial_state=xs[5],backend='reference_chunk',chunk_size=64)
    torch.testing.assert_close(chunk_out,out,rtol=0,atol=0)
    torch.testing.assert_close(chunk_final,final,rtol=0,atol=0)
    cut = 32 if t <= 64 else 64
    before,state = gdn(*(x[:cut] for x in xs[:5]),initial_state=xs[5])
    after,split_final = gdn(*(x[cut:] for x in xs[:5]),initial_state=state,backend='reference_chunk')
    torch.testing.assert_close(after,out[cut:],rtol=0,atol=0)
    torch.testing.assert_close(split_final,final,rtol=0,atol=0)
    full_loss = final.square().sum() if terminal_only else out[cut:].square().sum()
    chunk_loss = chunk_final.square().sum() if terminal_only else chunk_out[cut:].square().sum()
    split_loss = split_final.square().sum() if terminal_only else after.square().sum()
    full_grad = torch.autograd.grad(full_loss,xs,allow_unused=True)
    chunk_grad = torch.autograd.grad(chunk_loss,xs,allow_unused=True)
    split_grad = torch.autograd.grad(split_loss,xs,allow_unused=True)
    for x,a,b,c in zip(xs,full_grad,chunk_grad,split_grad):
        a,b,c = (torch.zeros_like(x) if z is None else z for z in (a,b,c))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(a,c,rtol=0,atol=0)
    # q reads state but never writes it. Early q has correctly ZERO late-loss
    # gradient; k/v/forget/write gates and initial_state carry the state path.
    if full_grad[0] is not None:
        assert torch.count_nonzero(full_grad[0][:cut]) == 0
    for gradient in full_grad[1:5]:
        assert torch.count_nonzero(gradient[:cut]) > 0
    assert torch.count_nonzero(full_grad[5]) > 0


def test_state_chain_finite_difference_and_empty_sequence():
    xs = make_inputs(t=4,hq=1,hkv=1,k=2,v=3)
    def loss(values):
        _,state = gdn(*(x[:2] for x in values[:5]),initial_state=values[5])
        out,final = gdn(*(x[2:] for x in values[:5]),initial_state=state)
        return out.square().sum()+final.square().sum()
    gradients = torch.autograd.grad(loss(xs),xs)
    for pi in range(6):
        a,b = [x.detach().clone() for x in xs],[x.detach().clone() for x in xs]
        eps = 1e-3
        a[pi].view(-1)[0] += eps
        b[pi].view(-1)[0] -= eps
        numerical = (loss(a)-loss(b))/(2*eps)
        torch.testing.assert_close(gradients[pi].view(-1)[0],numerical,atol=2e-4,rtol=1e-2)
    out,final = gdn(*(x[:0] for x in xs[:5]),initial_state=xs[5])
    assert out.shape == (0,1,3)
    torch.testing.assert_close(final,xs[5])


def test_backend_errors_and_numerics():
    spec = gdn_numerics_spec('reference',torch.bfloat16)
    assert spec['initial_state'] == spec['final_state'] == spec['inter_chunk_snapshot'] == 'float32'
    spec = gdn_numerics_spec('fast',torch.bfloat16)
    assert spec['final_state'] == 'float32' and spec['inter_chunk_snapshot'] == 'bfloat16'
    xs = make_inputs()
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError,match='CUDA'):
            gdn(*xs[:5],initial_state=xs[5],backend='fast')


@requires_fla
def test_cuda_fla_forward_backward():
    xs = make_inputs()
    values = [x.detach().cuda().bfloat16().requires_grad_() for x in xs]
    ref,rf = gdn(*values[:5],initial_state=values[5],backend='reference')
    fast,ff = gdn(*values[:5],initial_state=values[5],backend='fast')
    torch.testing.assert_close(fast.float(),ref,atol=0.02,rtol=0.04)
    torch.testing.assert_close(ff,rf,atol=0.02,rtol=0.04)
    fg = torch.autograd.grad(fast.float().square().sum()+ff.square().sum(),values)
    rg = torch.autograd.grad(ref.square().sum()+rf.square().sum(),values)
    for a,b in zip(fg,rg):
        torch.testing.assert_close(a,b,atol=0.04,rtol=0.08)


def test_fla_adapter_static_training_contract():
    import ast
    from pathlib import Path
    from questra_core.ops import gdn as module
    tree = ast.parse(Path(module.__file__).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
             and n.func.id == 'chunk_gated_delta_rule']
    assert len(calls) == 1
    kwargs = {k.arg:k.value for k in calls[0].keywords}
    for key,expected in (('scale',1.0),('state_v_first',False),
                         ('use_qk_l2norm_in_kernel',False),('use_beta_sigmoid_in_kernel',False),
                         ('use_gate_in_kernel',False),('return_intermediate_states',False),('use_graph',False)):
        assert ast.literal_eval(kwargs[key]) == expected
    assert gdn_numerics_spec('fast',torch.float32)['inter_chunk_snapshot'] == 'bfloat16'


def test_zero_initial_state_gives_exact_zero_step0_log_rho_gradient():
    xs = make_inputs(t=5,hq=4,hkv=2,k=16,v=16)
    for backend in ('reference','reference_chunk'):
        out,final = gdn(*xs[:5],initial_state=None,backend=backend)
        dg, = torch.autograd.grad(out.square().sum()+final.square().sum(),(xs[3],))
        assert torch.count_nonzero(dg[0]) == 0
        assert torch.count_nonzero(dg[1:]) > 0
    if torch.cuda.is_available() and importlib.util.find_spec('triton') and importlib.util.find_spec('fla'):
        cxs = [x.detach().cuda().bfloat16().requires_grad_() for x in xs[:5]]
        out,final = gdn(*cxs,initial_state=None,backend='fast')
        dg, = torch.autograd.grad(out.float().square().sum()+final.square().sum(),(cxs[3],))
        assert torch.count_nonzero(dg[0]) == 0
        assert torch.count_nonzero(dg[1:]) > 0



def test_reference_state_remains_fp32_under_outer_autocast():
    xs = make_inputs()
    plain,pf = gdn(*xs[:5],initial_state=xs[5],backend='reference')
    with torch.autocast('cpu',dtype=torch.bfloat16):
        cast,cf = gdn(*xs[:5],initial_state=xs[5],backend='reference')
    assert cast.dtype == cf.dtype == torch.float32
    torch.testing.assert_close(cast,plain,atol=0,rtol=0)
    torch.testing.assert_close(cf,pf,atol=0,rtol=0)


@requires_fla
@pytest.mark.parametrize("length",[63,64,65])
@pytest.mark.parametrize("widths",[(16,32),(128,128)])
def test_cuda_bf16_chunk_boundaries_and_real_state(length,widths):
    key_width,value_width=widths
    values=[x.detach().cuda().bfloat16().requires_grad_() for x in
            make_inputs(t=length,hq=16,hkv=8,k=key_width,v=value_width)]
    # The production initial/final states are FP32 even with BF16 projections.
    values[5]=values[5].detach().float().requires_grad_()
    ref,rf=gdn(*values[:5],initial_state=values[5],backend="reference")
    fast,ff=gdn(*values[:5],initial_state=values[5],backend="fast")
    assert ff.shape==(16,value_width,key_width) and ff.dtype==torch.float32
    assert fast.dtype==torch.bfloat16
    torch.testing.assert_close(fast.float(),ref,atol=.02,rtol=.04)
    torch.testing.assert_close(ff,rf,atol=.02,rtol=.04)
    weights=torch.randn_like(ref)
    state_weights=torch.randn_like(rf)
    fg=torch.autograd.grad((fast.float()*weights).sum()+(ff*state_weights).sum(),values)
    rg=torch.autograd.grad((ref*weights).sum()+(rf*state_weights).sum(),values)
    for a,b in zip(fg,rg):
        torch.testing.assert_close(a,b,atol=.04,rtol=.08)


@requires_fla
@pytest.mark.parametrize("length",[63,64,65])
@pytest.mark.parametrize("terminal_only",[False,True])
def test_cuda_cross_call_late_loss_reaches_early_parameters_and_initial_state(length,terminal_only):
    # Independent early/late projection weights make an early-parameter gradient
    # possible only through the returned state; a detached state fails this test.
    torch.manual_seed(501)
    cut=32 if length<=64 else 64
    inputs=torch.randn(length,8,device="cuda",dtype=torch.bfloat16)*.2
    parameters=[(torch.randn(8,4*16,device="cuda")*.1).requires_grad_() for _ in range(2)]
    initial=(torch.randn(4,16,16,device="cuda")*.1).requires_grad_()
    params=parameters+[initial]
    def run(backend,split):
        early=inputs[:cut]@parameters[0].to(torch.bfloat16)
        late=inputs[cut:]@parameters[1].to(torch.bfloat16)
        projected=torch.cat((early,late)).reshape(length,4,16)
        q=projected
        k=projected[:,:2]
        v=projected[:,:2]*.7
        gates=projected.float().mean(-1)
        log_rho=-torch.nn.functional.softplus(gates)*.05
        eta=gates.sigmoid()
        args=(q,k,v,log_rho,eta)
        if split:
            _,middle=gdn(*(x[:cut] for x in args),initial_state=initial,backend=backend)
            out,final=gdn(*(x[cut:] for x in args),initial_state=middle,backend=backend)
        else:
            out,final=gdn(*args,initial_state=initial,backend=backend)
            out=out[cut:]
        loss=final.square().sum() if terminal_only else out.float().square().sum()
        return out,final,torch.autograd.grad(loss,params)
    reference,ref_final,ref_grad=run("reference",False)
    full,full_final,full_grad=run("fast",False)
    split,split_final,split_grad=run("fast",True)
    for a,b in ((split,reference),(full,reference),(split_final,ref_final),(full_final,ref_final)):
        torch.testing.assert_close(a.float(),b.float(),atol=.02,rtol=.04)
    for gradients in (full_grad,split_grad):
        for actual,wanted in zip(gradients,ref_grad):
            assert torch.isfinite(actual).all() and actual.norm()>0
            torch.testing.assert_close(actual,wanted,atol=.04,rtol=.08)


@pytest.mark.parametrize("backend", ["reference", pytest.param("fast", marks=requires_fla)])
def test_segmented_gdn_matches_independent_paths_and_gradients(backend):
    # The main chain forks at rows 16 and 22. Two one-row shared SELF
    # junctions seed leaves, the main tail is 65 rows, and row 96 is a new root.
    offsets = (0, 17, 18, 23, 88, 89, 91, 92, 96, 97)
    parents = (-1, 16, 16, 22, 22, 17, 17, 88, -1)
    xs = make_inputs(t=offsets[-1], hq=4, hkv=2, k=16, v=32)[:5]
    if backend == "fast":
        xs = [x.detach().cuda().bfloat16().requires_grad_() for x in xs]

    out = segmented_gdn(*xs, offsets, parents, backend=backend, chunk_size=16)
    paths = {-1: []}
    pieces = []
    for start, stop, parent in zip(offsets, offsets[1:], parents):
        path = paths[parent] + list(range(start, stop))
        paths[stop - 1] = path
        replay, _ = gdn(*(x[path] for x in xs), backend="reference")
        pieces.append(replay[-(stop - start):])
    expected = torch.cat(pieces)
    output_tolerance = dict(atol=2e-2, rtol=4e-2) if backend == "fast" else dict(atol=2e-7, rtol=2e-6)
    torch.testing.assert_close(out.float(), expected, **output_tolerance)

    # Loss only at leaf endpoints. Interior q reads cannot affect these losses,
    # and the shared prefixes receive the sum of gradients from their children.
    rows = [87, 90, 91, 95, 96]
    gradients = torch.autograd.grad(out[rows].float().square().sum(), xs)
    expected_gradients = torch.autograd.grad(expected[rows].square().sum(), xs)
    gradient_tolerance = dict(atol=4e-2, rtol=8e-2) if backend == "fast" else dict(atol=5e-7, rtol=5e-6)
    for actual, wanted in zip(gradients, expected_gradients):
        torch.testing.assert_close(actual, wanted, **gradient_tolerance)
    assert torch.count_nonzero(gradients[0][:16]) == 0
    assert torch.count_nonzero(gradients[3][[0, 96]]) == 0
    for gradient in gradients[1:]:
        assert (gradient[[16, 17, 22, 88]].abs().sum(dim=tuple(range(1, gradient.ndim))) > 0).all()


def test_segmented_gdn_empty_rows_and_parent_boundaries():
    xs = make_inputs()[:5]
    empty = segmented_gdn(*(x[:0] for x in xs), (0,), ())
    assert empty.shape == (0, 4, 16)
    with pytest.raises(ValueError, match="last row"):
        segmented_gdn(*xs, (0, 3, 5), (-1, 1))
