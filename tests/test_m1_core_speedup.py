"""M1 numerical, gradient ownership, and allocation contracts."""
import ast
import copy
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import checkpoint

from questra_core.config import QuestraConfig
from questra_core.model import MasterLinear, QuestraModel
from questra_core.ops import event_bias_attn_triton
from questra_core.ops.event_bias_attn import event_bias_attention
from questra_core.ops.gdn import gated_delta_net_recurrence
from test_event_bias_attn import requires_triton
from test_gdn import requires_fla


def bf16_model(**overrides):
    torch.manual_seed(9)
    return QuestraModel(QuestraConfig.tiny(compute_dtype="bfloat16", **overrides))


def test_cache_lifetime_and_master_parameter_mutations():
    model = bf16_model()
    layer = model.layers[0].q_proj
    x = torch.randn(3, model.config.hidden_size)
    ids = model.ints([1, model.config.to_world_token_id])
    checkpoint_weights = copy.deepcopy(model.state_dict())
    expected = layer(x), model.embed_tokens(ids)
    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            torch.testing.assert_close(layer(x), expected[0], atol=0, rtol=0)
            torch.testing.assert_close(model.embed_tokens(ids), expected[1], atol=0, rtol=0)
            cache = model._weight_cache
            view = cache.entries[layer.weight][1]
            with model.step_weight_cache():
                assert cache.depth == 2
                layer(x)
                assert cache.entries[layer.weight][1] is view
                with model.step_weight_cache(direct_grad_accum=True):
                    assert cache.depth == 3 and model._weight_cache is cache
            assert cache.depth == 1
            model.layers[0].gdn.rho_proj(x)
            model.layers[0].mod.down(x)
            assert model.layers[0].gdn.rho_proj.weight not in cache.entries
            assert model.layers[0].mod.down.weight not in cache.entries
            with pytest.raises(RuntimeError, match="parameter changed"):
                model.load_state_dict(checkpoint_weights)
            with pytest.raises(RuntimeError, match="parameter changed"):
                model.to(torch.float64)
            with pytest.raises(RuntimeError, match="cannot invalidate active"):
                model.invalidate_weight_cache()
            with torch.no_grad():
                layer.weight.add_(1)
            with pytest.raises(RuntimeError, match="parameter changed"):
                layer(x)
    assert not cache.entries and model._weight_cache is layer._weight_cache is None

    model.begin_step_weight_cache()
    before = layer(x).detach()
    optimizer = torch.optim.SGD([layer.weight], lr=1)
    layer.weight.grad = torch.ones_like(layer.weight)
    optimizer.step()
    after = layer(x).detach()
    assert not torch.equal(after, before)
    torch.testing.assert_close(after, torch.nn.functional.linear(x.bfloat16(), layer.weight.bfloat16()),
                               atol=0, rtol=0)
    model.load_state_dict(checkpoint_weights)
    assert model._weight_cache is None
    torch.testing.assert_close(layer(x), expected[0], atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            layer(x)
            optimizer.step()
    assert model._weight_cache is None
    model.begin_step_weight_cache()
    layer(x)
    model.to("cpu")
    assert model._weight_cache is None

    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            out = layer(x)
            version = layer.weight._version
            layer.weight.data = torch.zeros_like(layer.weight)
            assert layer.weight._version == version
            out.float().sum().backward()
    assert model._weight_cache is None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_master_linear_fp32_accumulates_128_microgradients_with_bias(device):
    model = bf16_model()
    model.probe = MasterLinear(2, 2, torch.bfloat16, bias=True)
    model.to(device)
    x = torch.tensor([[1.0078125, 0.625]], dtype=torch.bfloat16, device=device)
    probe = model.probe
    seeds = [torch.ones_like(x)]
    seeds += [torch.full_like(seeds[0], 0.0001) for _ in range(127)]
    params = (probe.weight, probe.bias)
    standard = [torch.zeros_like(p) for p in params]
    for dy in seeds:
        for dest, grad in zip(standard, torch.autograd.grad(probe(x), params, dy)):
            dest.add_(grad)
    with model.step_weight_cache(direct_grad_accum=True):
        for dy in seeds:
            probe(x).backward(dy)
    expected = sum((dy.double().T @ x.double() for dy in seeds)).float()
    torch.testing.assert_close(probe.weight.grad, expected, atol=8e-6, rtol=0)
    for param, grad in zip(params, standard):
        assert param.grad.dtype == torch.float32
        torch.testing.assert_close(param.grad, grad, atol=2e-7, rtol=2e-7)
    lowp_total = seeds[0].clone()
    for dy in seeds[1:]:
        lowp_total.add_(dy)
    assert float(probe.bias.grad[0] - lowp_total[0, 0]) > 0.01


def test_tied_gradients_combine_with_checkpoint_and_unused_parameters_stay_none():
    model = bf16_model(num_hidden_layers=2)
    saved = copy.deepcopy(model)
    c = model.config
    ids = model.ints([1, c.to_self_token_id, 1, c.to_world_token_id])
    targets = [c.plain_vocab_size - 1, c.plain_vocab_size, c.to_world_token_id, c.to_self_token_id]

    def loss(m, use_checkpoint):
        embedded = m.embed_tokens(ids)
        assert embedded.requires_grad
        project = m.layers[0].o_proj
        h = checkpoint(project, embedded, use_reentrant=False) if use_checkpoint else project(embedded)
        return sum(t.square().sum() for t in m.compute_head_stats(h, targets, chunk_size=7))

    masters = lambda m: (m.vocab_legacy, m.vocab_switch, m.b_to_self, m.b_to_world, m.layers[0].o_proj.weight)
    standard_loss = loss(saved, False)
    expected = torch.autograd.grad(standard_loss, masters(saved))
    with model.step_weight_cache(direct_grad_accum=True):
        direct_loss = loss(model, True)
        torch.testing.assert_close(direct_loss, standard_loss, rtol=0, atol=0)
        direct_loss.backward()
    for param, wanted in zip(masters(model), expected):
        torch.testing.assert_close(param.grad, wanted, rtol=2e-6, atol=2e-7)
    assert model.vocab_reserved.grad is None
    assert all(p.grad is None for p in saved.parameters())

    model.zero_grad(set_to_none=True)
    model.b_to_self.requires_grad_(False)
    with model.step_weight_cache(direct_grad_accum=True):
        project = model.layers[0].o_proj
        empty = model.embed_tokens(ids[:0])
        sum(t.sum() for t in model.compute_head_stats(project(empty), [])).backward()
        assert all(p.grad is None for p in model.parameters())
        project(model.embed_tokens(ids[:1])).float().sum().backward()
        assert model.vocab_legacy.grad is not None
        assert model.vocab_switch.grad is None
        h = torch.ones(1, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        model.compute_head_stats(h, [c.to_self_token_id])[2].sum().backward()
        assert model.b_to_self.grad is model.b_to_world.grad is model.vocab_reserved.grad is None
        assert model.vocab_switch.grad[0].count_nonzero() == c.hidden_size
        assert model.vocab_switch.grad[1].count_nonzero() == 0

    model.zero_grad(set_to_none=True)
    with model.step_weight_cache(direct_grad_accum=True):
        projected = model.layers[0].o_proj(model.embed_tokens(ids[:1]))
        model.compute_head_stats(projected, [-100])[2].sum().backward()
        assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("chunk_size", [3, 7, 128, 4096, 16384])
def test_head_chunks_cross_plain_and_switch_boundaries(chunk_size):
    model = bf16_model(v_doc_size=16401, plain_vocab_size=16381, head_chunk_size=128)
    model.runtime_head_chunk_size = chunk_size
    h = torch.randn(5, model.config.hidden_size, requires_grad=True)
    c = model.config
    targets = [c.plain_vocab_size - 1, c.plain_vocab_size, c.v_doc_size - 1,
               c.to_self_token_id, c.to_world_token_id]
    inputs = (h, model.vocab_legacy, model.vocab_switch, model.b_to_self, model.b_to_world)
    expected = model.compute_head_stats(h, targets, chunk_size=16384)
    expected_grads = torch.autograd.grad(sum(t.sum() for t in expected), inputs)
    with model.step_weight_cache():
        stats = model.compute_head_stats(h, targets)
        gradients = torch.autograd.grad(sum(t.sum() for t in stats), inputs)
    for values, wanted in ((stats, expected), (gradients, expected_grads)):
        for a, b in zip(values, wanted):
            torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-5)
    assert c.to_dict()["head_chunk_size"] == 128
    assert "runtime_head_chunk_size" not in c.to_dict()
    assert QuestraConfig().head_chunk_size == 16384


@pytest.mark.parametrize("operation", ["embedding", "projection"])
def test_one_full_fp32_gradient_allocation_per_vocab_operation(operation):
    model = bf16_model(v_doc_size=151669, plain_vocab_size=151643,
                       hidden_size=4, intermediate_size=8)
    targets = model.ints([1, 151642, 151643, 151668, 151669, 151670])
    master = model.vocab_legacy

    class FullTableAudit(TorchDispatchMode):
        def __init__(self):
            self.tables = {}
            self.projected_rows = []

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            out = op(*args, **(kwargs or {}))
            if op == torch.ops.aten.mm.default and args[0].shape[1] == model.config.hidden_size and out.shape[1] > 6:
                self.projected_rows.append(out.shape[0])
            for tensor in tree_leaves(out):
                if (isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32
                        and tensor.shape == master.shape and tensor.data_ptr() != master.data_ptr()):
                    # Keep storage alive so pointer reuse cannot hide another allocation.
                    self.tables[tensor.data_ptr()] = tensor
            return out

    audit = FullTableAudit()
    with model.step_weight_cache(), audit:
        if operation == "embedding":
            loss = model.embed_tokens(targets).sum()
        else:
            h = torch.randn(len(targets), model.config.hidden_size)
            stats = model.compute_head_stats(h, targets, token_chunk_size=2)
            loss = sum(t.sum() for t in stats)
        grad, = torch.autograd.grad(loss, master)
    assert audit.tables.keys() == {grad.data_ptr()}
    if operation == "projection":
        assert audit.projected_rows and max(audit.projected_rows) == 2


def attention_case(shared, group, device, dtype):
    generator = torch.Generator(device=device).manual_seed(103)

    def x(*shape):
        return (torch.randn(shape, device=device, dtype=dtype, generator=generator) * .3).requires_grad_()

    def ints(values):
        return torch.tensor(values, device=device)

    qcu = ints([0, 43, 67, 138])
    n = int(qcu[-1])
    kcu = None if shared else ints([0, 28, 28, 83])
    tail_lengths = [8, 5, 7] if shared else [28, 0, 55]
    offsets = ints([0, 37, 150]) if shared else None
    tail_clocks = torch.arange(8, device=device) if shared else torch.cat(
        [torch.arange(t, device=device) for t in tail_lengths])
    row_counts = qcu.diff().tolist()
    end = torch.cat([torch.arange(rows, device=device) % (length + 1)
                     for rows, length in zip(row_counts, tail_lengths)])
    pe = (torch.arange(n, device=device) // 3) % 10
    qc = (torch.arange(n, device=device) % 61) + 160
    pc = torch.arange(9, device=device)
    q, k, v, pk, pv = x(n, 2 * group, 6), x(tail_clocks.numel(), 2, 6), x(tail_clocks.numel(), 2, 6), x(9, 2, 6), x(9, 2, 6)
    bias = x(2 * group, 60)
    return (q, k, v, qc, tail_clocks, end, bias), dict(
        q_cu_seqlens=qcu, k_cu_seqlens=kcu, prefix_k=pk, prefix_v=pv, prefix_k_clock=pc,
        prefix_visible_end=pe, k_seq_shared=shared, seq_k_clock_offset=offsets,
    )


def materialized_reference(args, kwargs):
    q, k, v, qc, kc, end, bias = args
    pk, pv, pc, pe = (kwargs[name] for name in (
        "prefix_k", "prefix_v", "prefix_k_clock", "prefix_visible_end"))
    qcu = kwargs["q_cu_seqlens"].tolist()
    kcu, offsets = kwargs["k_cu_seqlens"], kwargs["seq_k_clock_offset"]
    out = torch.zeros_like(q)
    for seq, (a, b) in enumerate(zip(qcu, qcu[1:])):
        c, d = (0, k.shape[0]) if kcu is None else kcu[seq:seq + 2].tolist()
        clocks = kc[c:d] if offsets is None else kc[c:d] + offsets[seq]
        for count in range(pk.shape[0] + 1):
            rows = (pe[a:b] == count).nonzero(as_tuple=True)[0] + a
            joined = event_bias_attention(
                q[rows], torch.cat((pk[:count], k[c:d])), torch.cat((pv[:count], v[c:d])),
                qc[rows], torch.cat((pc[:count], clocks)), end[rows] + count, bias, backend="reference",
            )
            out = out.index_copy(0, rows, joined)
    return out


def attention_vjp(out, args, kwargs, dy):
    q, k, v, _, _, _, bias = args
    return torch.autograd.grad(out, (q, kwargs["prefix_k"], kwargs["prefix_v"], k, v, bias), dy)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("group", [1, 2])
def test_double_interval_matches_materialized_attention_and_all_gradients(shared, group):
    args, kwargs = attention_case(shared, group, "cpu", torch.float32)
    actual = event_bias_attention(*args, **kwargs, backend="reference")
    expected = materialized_reference(args, kwargs)
    dq = torch.linspace(-1, 1, actual.numel()).reshape_as(actual)
    ag = attention_vjp(actual, args, kwargs, dq)
    eg = attention_vjp(expected, args, kwargs, dq)
    for got, want in zip((actual, *ag), (expected, *eg)):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=2e-5)
    end, pe = args[-2], kwargs["prefix_visible_end"]
    assert ((end == 0) & (pe > 0)).any() and ((end > 0) & (pe == 0)).any()
    empty = (end == 0) & (pe == 0)
    assert empty.any() and actual[empty].count_nonzero() == ag[0][empty].count_nonzero() == 0


def test_double_interval_rejects_future_keys_in_either_segment():
    args, kwargs = attention_case(True, 2, "cpu", torch.float32)
    with pytest.raises(ValueError, match="negative event distance"):
        event_bias_attention(*args, **dict(kwargs, prefix_k_clock=kwargs["prefix_k_clock"] + 500))
    with pytest.raises(ValueError, match="negative event distance"):
        event_bias_attention(*args, **dict(kwargs, seq_k_clock_offset=torch.tensor([0, 37, 500])))
    with pytest.raises(ValueError, match="visible_end outside"):
        event_bias_attention(*args, **dict(kwargs, prefix_visible_end=kwargs["prefix_visible_end"] + 10))


def test_triton_tensor_core_and_public_ast_contract():
    funcs = {node.name: node for node in ast.walk(ast.parse(Path(event_bias_attn_triton.__file__).read_text()))
             if isinstance(node, ast.FunctionDef)}
    assert {"_distance_bucket", "_forward", "_backward_q", "_backward_kv", "_backward_bias"} <= funcs.keys()
    assert [a.arg for a in funcs["triton_event_bias_attention"].args.args] == [
        "q", "k", "v", "qc", "kc", "end", "starts", "bias", "scale",
    ]
    calls = [node for function in funcs.values() for node in ast.walk(function)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)]
    assert all(call.func.attr != "atomic_add" for call in calls)
    dots = [call for call in calls if call.func.attr == "dot"]
    assert len(dots) >= 6 and all(
        any(kw.arg == "input_precision" and ast.literal_eval(kw.value) == "ieee" for kw in dot.keywords)
        for dot in dots
    )


@requires_triton
@pytest.mark.parametrize("shared,group", [(False, 1), (False, 2), (True, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_double_interval_vjp_is_deterministic(shared, group, dtype):
    args, kwargs = attention_case(shared, group, "cuda", dtype)
    ref = event_bias_attention(*args, **kwargs, backend="reference")
    dy = torch.linspace(-1, 1, ref.numel(), device=ref.device, dtype=dtype).reshape_as(ref)
    expected = (ref, *attention_vjp(ref, args, kwargs, dy))
    first = None
    for _ in range(5):
        actual = event_bias_attention(*args, **kwargs, backend="fast")
        result = (actual, *attention_vjp(actual, args, kwargs, dy))
        if first is None:
            first = result
            tolerance = 3e-5 if dtype == torch.float32 else .008
            for got, want in zip(result, expected):
                torch.testing.assert_close(got, want, rtol=tolerance, atol=tolerance)
        else:
            assert all(torch.equal(a, b) for a, b in zip(result, first))


def test_encode_world_content_matches_irregular_clock_reference_and_encodes_28_layers():
    model = bf16_model(num_hidden_layers=28)
    ids = [1, 2, 3, 4, 5]
    kvs, h = model.encode_world_content(ids, backend="reference")
    expected, inputs = model.content_stream(ids, [0, 1, 44, 56, 57], backend="reference")
    assert len(kvs) == 28 and len(h) == 1 and len(inputs) == 28
    for got, want in zip((*[t for kv in kvs for t in kv], h[-1]),
                         (*[t for kv in expected for t in kv], inputs[-1])):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
    with model.step_weight_cache(direct_grad_accum=True):
        recomputed, full = model.encode_world_content(
            ids, backend="reference", gradient_checkpointing=True, return_layer_inputs=True)
        assert len(full) == 28 and full[0].requires_grad
        torch.testing.assert_close(recomputed[-1][0], kvs[-1][0], rtol=0, atol=0)
        recomputed[-1][0].float().sum().backward()
    assert model.vocab_legacy.grad is not None
    assert model.layers[0].q_proj.weight.grad is not None
    assert model.vocab_switch.grad is None


def gdn_batch_inputs(device, dtype):
    b, h, hk = 4, 4, 2
    t, k, v = (6, 3, 5) if device == "cpu" else (66, 16, 32)
    generator = torch.Generator(device=device).manual_seed(615)

    def rand(*shape):
        return .2 * torch.randn(shape, generator=generator, device=device, dtype=dtype)

    initial = rand(b, h, v, k).float()
    initial[0].zero_()
    args = (rand(b, t, h, k), rand(b, t, hk, k), rand(b, t, hk, v),
            -rand(b, t, h).abs(), rand(b, t, h).sigmoid(), initial)
    return tuple(x.requires_grad_() for x in args), [t, 3, 0, 1]


def compare_gdn_batch(device, dtype, backend, tolerance):
    xs, lengths = gdn_batch_inputs(device, dtype)
    out, state = gated_delta_net_recurrence(*xs, backend=backend, seq_lengths=lengths)
    assert torch.equal(state[2], xs[-1][2]) and not out[2].count_nonzero()
    states, outputs = [], []
    for b, n in enumerate(lengths):
        o, s = gated_delta_net_recurrence(*(x[b, :n] for x in xs[:-1]), xs[-1][b], backend=backend)
        outputs.append(torch.nn.functional.pad(o.to(out.dtype), (0, 0, 0, 0, 0, out.shape[1] - n)))
        states.append(s)
    other_out, other_state = torch.stack(outputs), torch.stack(states)

    def loss(o, s):
        return o.float().square().sum() + s.square().sum()

    gs = torch.autograd.grad(loss(out, state), xs)
    expected = torch.autograd.grad(loss(other_out, other_state), xs)
    for got, want in zip((out, state, *gs), (other_out, other_state, *expected)):
        torch.testing.assert_close(got, want, atol=tolerance, rtol=tolerance)
    for b, n in enumerate(lengths):
        assert all(g[b, n:].count_nonzero() == 0 for g in gs[:-1])
    assert torch.equal(gs[-1][2], 2 * xs[-1][2])


def test_varlen_gdn_reference_and_explicit_zero_initial_state_derivative():
    compare_gdn_batch("cpu", torch.float32, "reference", 2e-7)
    q = torch.ones(1, 1, 1)
    v = torch.ones(1, 1, 2)
    g = torch.full((1, 1), -0.7, requires_grad=True)
    initial = torch.zeros(1, 2, 1, requires_grad=True)
    args = q, q, v, g, torch.zeros_like(g)
    _, none = gated_delta_net_recurrence(*args)
    _, explicit = gated_delta_net_recurrence(*args, initial_state=initial)
    assert torch.equal(none, explicit)
    dg_none, = torch.autograd.grad(none.sum(), (g,))
    dg_zero, dinit = torch.autograd.grad(explicit.sum(), (g, initial), create_graph=True)
    assert dg_none.item() == dg_zero.item() == 0
    torch.testing.assert_close(dinit, g.exp().expand_as(initial))
    mixed, = torch.autograd.grad(dinit.sum(), (g,))
    torch.testing.assert_close(mixed, 2 * g.exp())
    _, nonzero = gated_delta_net_recurrence(*args, initial_state=torch.ones_like(initial))
    dg_nonzero, = torch.autograd.grad(nonzero.sum(), (g,))
    torch.testing.assert_close(dg_nonzero, 2 * g.exp())


@requires_fla
def test_cuda_varlen_fla_padding_and_initial_state_vjp():
    compare_gdn_batch("cuda", torch.bfloat16, "fast", .025)


def test_gdn_module_batched_input_matches_individual_sequences():
    model = bf16_model()
    gdn = model.layers[0].gdn
    x = torch.randn(3, 4, model.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    dt = torch.arange(12).reshape(3, 4)
    state = torch.randn(3, 4, 4, 4, requires_grad=True)
    out, final = gdn(x, dt, state, "reference", seq_lengths=[0, 4, 2])
    assert not out[0].count_nonzero() and not out[2, 2:].count_nonzero()
    expected_final, expected_out = [], []
    for i, n in enumerate([0, 4, 2]):
        o, s = gdn(x[i, :n], dt[i, :n], state[i], "reference")
        torch.testing.assert_close(out[i, :n], o, rtol=0, atol=0)
        expected_final.append(s)
        expected_out.append(o.float().sum())
    wanted = torch.stack(expected_final)
    torch.testing.assert_close(final, wanted)
    ag = torch.autograd.grad(out.float().sum() + final.square().sum(), (x, state))
    eg = torch.autograd.grad(sum(expected_out) + wanted.square().sum(), (x, state))
    for got, want in zip(ag, eg):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_review_regressions_head_adamw_unused_and_standard_empty_grads():
    from questra_core.ops.split_vocab_head import self_vself_nll, world_vdoc_nll

    # 1. A switch-only target must leave vocab_legacy untouched by AdamW.
    model = bf16_model(num_hidden_layers=1)
    c = model.config
    legacy_before = model.vocab_legacy.detach().clone()
    b_world_before = model.b_to_world.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    h = torch.randn(2, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    with model.step_weight_cache(direct_grad_accum=True):
        stats = model.compute_head_stats(h, [-100, c.to_self_token_id])
        stats[2][1].backward()
    assert model.vocab_legacy.grad is None and model.b_to_world.grad is None
    assert model.vocab_switch.grad is not None and model.b_to_self.grad is not None
    opt.step()
    assert model.vocab_legacy not in opt.state and model.b_to_world not in opt.state
    assert torch.equal(model.vocab_legacy, legacy_before)
    assert torch.equal(model.b_to_world, b_world_before)

    # 2. Pure-World batch plus all-False masked Self loss must not touch vocab_switch or b_to_world.
    model = bf16_model(num_hidden_layers=1)
    switch_before = model.vocab_switch.detach().clone()
    b_world_before = model.b_to_world.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    h = torch.randn(3, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    with model.step_weight_cache(direct_grad_accum=True):
        stats = model.compute_head_stats(h, [1, 2, c.eos_token_id])
        world_loss, _ = world_vdoc_nll(stats, torch.tensor([True, True, True]))
        self_loss, _ = self_vself_nll(stats, torch.tensor([False, False, False]))
        (world_loss + self_loss).backward()
    assert model.vocab_switch.grad is None and model.b_to_self.grad is None and model.b_to_world.grad is None
    opt.step()
    assert model.vocab_switch not in opt.state and model.b_to_world not in opt.state
    assert torch.equal(model.vocab_switch, switch_before)
    assert torch.equal(model.b_to_world, b_world_before)

    # 3. A lookup or linear operation without any matching rows does not use its table.
    for dtype in ("float32", "bfloat16"):
        m = QuestraModel(QuestraConfig.tiny(compute_dtype=dtype, num_hidden_layers=1))
        emb = m.embed_tokens(m.ints([1, 2]))
        gl, gs = torch.autograd.grad(emb.float().sum(), (m.vocab_legacy, m.vocab_switch), allow_unused=True)
        assert gl.count_nonzero() > 0 and gs is None
        lin = MasterLinear(4, 3, getattr(torch, dtype), bias=True)
        empty_out = lin(torch.empty((0, 4), dtype=getattr(torch, dtype), requires_grad=True))
        gw, gb = torch.autograd.grad(empty_out.float().sum(), (lin.weight, lin.bias), allow_unused=True)
        assert gw is gb is None


def test_review_regressions_gdn_empty_autocast_and_narrow_lengths():
    # 1. All-zero seq_lengths in direct_grad_accum=True must leave all GDN parameter grads as None.
    model = bf16_model(num_hidden_layers=1)
    gdn = model.layers[0].gdn
    x = torch.randn(2, 2, model.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    dt = torch.zeros((2, 2), dtype=torch.long)
    init = torch.randn(2, model.config.num_attention_heads, model.config.head_dim,
                       model.config.head_dim, requires_grad=True)
    with model.step_weight_cache(direct_grad_accum=True):
        out, final = gdn(x, dt, init, "reference", seq_lengths=[0, 0])
        (out.float().sum() + final.square().sum()).backward()
    assert out.count_nonzero() == 0
    assert all(p.grad is None for p in gdn.parameters())
    torch.testing.assert_close(init.grad, 2 * init)

    # 2. Outer BF16 autocast must not downcast FP32 MasterLinear or fail on T=0 GDN backward.
    fp32_linear = MasterLinear(4, 3, torch.float32, bias=True)
    inp = torch.randn(2, 4, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        res = fp32_linear(inp)
        assert res.dtype == torch.float32
        res.sum().backward()
        empty_x = torch.randn(0, model.config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
        out0, final0 = gdn(empty_x, torch.zeros(0, dtype=torch.long), None, "reference")
        (out0.float().sum() + final0.sum()).backward()

    # 3. Narrow integer seq_lengths (int8 / uint8) with T=256 must be accepted.
    q = torch.randn(1, 256, 2, 4)
    k = torch.randn(1, 256, 1, 4)
    v = torch.randn(1, 256, 1, 4)
    g = -torch.rand(1, 256, 2)
    beta = torch.rand(1, 256, 2)
    for narrow_dtype in (torch.int8, torch.uint8):
        o_narrow, s_narrow = gated_delta_net_recurrence(
            q, k, v, g, beta, seq_lengths=torch.tensor([1], dtype=narrow_dtype), backend="reference")
        o_ref, s_ref = gated_delta_net_recurrence(
            q, k, v, g, beta, seq_lengths=torch.tensor([1], dtype=torch.int64), backend="reference")
        torch.testing.assert_close(o_narrow, o_ref, atol=0, rtol=0)
        torch.testing.assert_close(s_narrow, s_ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_lowp_constant_value_nonuniform_bias_zero_dbias_formula(dtype):
    import math
    # Exact replay of event_bias_attn_triton._forward and _backward_q delta = sum(p*dp)/sum(p):
    # constant V=1 with nonuniform bias [0, -ln(3)] across 64 queries, D=128 must yield exact 0 dBias.
    nq, d = 64, 128
    q = torch.zeros((nq, d), dtype=dtype)
    k = torch.zeros((2, d), dtype=dtype)
    v = torch.ones((2, d), dtype=dtype)
    do = torch.ones((nq, d), dtype=dtype)
    bias = torch.tensor([0.0, -math.log(3.0)], dtype=torch.float32)
    log2e = 1.4426950408889634
    score = ((q.float() @ k.float().T) * (d ** -0.5) + bias[None, :]) * log2e
    m = score.max(dim=1).values
    p_fwd = torch.exp2(score - m[:, None])
    l = p_fwd.sum(dim=1)
    lse = m + torch.log2(l)
    p = torch.exp2(score - lse[:, None])
    dp = do.float() @ v.float().T
    delta = (p * dp).sum(dim=1) / p.sum(dim=1).clamp(min=1e-30)
    ds = p * (dp - delta[:, None])
    dbias = ds.sum(dim=0)
    torch.testing.assert_close(dbias, torch.zeros_like(dbias), atol=0, rtol=0)


@requires_triton
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_cuda_triton_constant_value_nonuniform_bias_zero_dbias(dtype):
    import math
    rng = torch.Generator(device="cuda").manual_seed(20261211)
    q = torch.randn((64, 2, 128), generator=rng, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn((4, 1, 128), generator=rng, device="cuda", dtype=dtype, requires_grad=True)
    pk = torch.randn((3, 1, 128), generator=rng, device="cuda", dtype=dtype, requires_grad=True)
    v_vec = torch.randn((1, 1, 128), generator=rng, device="cuda", dtype=dtype)
    v = v_vec.expand(4, 1, 128).clone().requires_grad_(True)
    pv = v_vec.expand(3, 1, 128).clone().requires_grad_(True)
    bias = torch.linspace(-0.7, 0.5, 120, device="cuda", dtype=torch.float32).reshape(2, 60).requires_grad_(True)
    do = torch.randn((64, 2, 128), generator=rng, device="cuda", dtype=dtype)

    # 1. Dual-interval prefix + packed private tail with random upstream dO.
    q_cu = torch.tensor([0, 31, 64], device="cuda", dtype=torch.int32)
    k_cu = torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32)
    qc = torch.arange(10, 74, device="cuda", dtype=torch.long)
    kc = torch.tensor([8, 9, 8, 9], device="cuda", dtype=torch.long)
    pkc = torch.tensor([1, 3, 5], device="cuda", dtype=torch.long)
    end = torch.full((64,), 2, device="cuda", dtype=torch.long)
    pend = torch.full((64,), 3, device="cuda", dtype=torch.long)
    out1 = event_bias_attention(
        q, k, v, qc, kc, end, bias, backend="fast",
        q_cu_seqlens=q_cu, k_cu_seqlens=k_cu,
        prefix_k=pk, prefix_v=pv, prefix_k_clock=pkc, prefix_visible_end=pend,
    )
    dbias1, = torch.autograd.grad((out1.float() * do.float()).sum(), (bias,))
    assert torch.count_nonzero(dbias1).item() == 0

    # 2. Dual-interval prefix + k_seq_shared tail with seq_k_clock_offset and random upstream dO.
    kc_shared = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.long)
    offset = torch.tensor([5, 7], device="cuda", dtype=torch.long)
    end_shared = torch.full((64,), 4, device="cuda", dtype=torch.long)
    out2 = event_bias_attention(
        q, k, v, qc, kc_shared, end_shared, bias, backend="fast",
        q_cu_seqlens=q_cu, prefix_k=pk, prefix_v=pv, prefix_k_clock=pkc,
        prefix_visible_end=pend, k_seq_shared=True, seq_k_clock_offset=offset,
    )
    dbias2, = torch.autograd.grad((out2.float() * do.float()).sum(), (bias,))
    assert torch.count_nonzero(dbias2).item() == 0


def test_second_review_regressions_fp32_cache_autocast_slice_and_gdn_width():
    from questra_core.ops.split_vocab_head import self_vself_nll, world_vdoc_nll

    # 1. FP32 head override, head scalar bias, and FP32 MasterLinear mutations inside step_weight_cache.
    model = bf16_model(num_hidden_layers=1)
    h = torch.randn(2, model.config.hidden_size, requires_grad=True)
    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            stats = model.compute_head_stats(h, [1, 2], compute_dtype=torch.float32)
            model.vocab_legacy.data = torch.zeros_like(model.vocab_legacy)
            torch.autograd.grad(stats[0].sum(), (h,))
    model = bf16_model(num_hidden_layers=1)
    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            model.compute_head_stats(h, [1, 2], compute_dtype=torch.float32)
            with torch.no_grad():
                model.b_to_self.add_(1)
    with pytest.raises(RuntimeError, match="parameter changed"):
        with model.step_weight_cache():
            model.layers[0].gdn.eta_proj(h.detach())
            with torch.no_grad():
                model.layers[0].gdn.eta_proj.weight.add_(1)

    # 2. Non-empty FP32 MasterLinear backward inside outer BF16 autocast keeps exact FP32 dX and dW.
    for use_bias in (False, True):
        lin_ac = MasterLinear(8, 6, torch.float32, bias=use_bias)
        lin_ref = copy.deepcopy(lin_ac)
        x_ac = torch.randn(4, 8, requires_grad=True)
        x_ref = x_ac.detach().clone().requires_grad_(True)
        dy = torch.randn(4, 6)
        out_ref = lin_ref(x_ref)
        out_ref.backward(dy)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out_ac = lin_ac(x_ac)
            out_ac.backward(dy)
        torch.testing.assert_close(out_ac, out_ref, atol=0, rtol=0)
        torch.testing.assert_close(x_ac.grad, x_ref.grad, atol=0, rtol=0)
        torch.testing.assert_close(lin_ac.weight.grad, lin_ref.weight.grad, atol=0, rtol=0)
        if use_bias:
            torch.testing.assert_close(lin_ac.bias.grad, lin_ref.bias.grad, atol=0, rtol=0)

    # 3. Slicing yields zero upstream derivatives for the other executed rows.
    model = bf16_model(num_hidden_layers=1)
    c = model.config
    legacy_before = model.vocab_legacy.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    with model.step_weight_cache(direct_grad_accum=True):
        emb = model.embed_tokens(model.ints([1, c.to_self_token_id]))
        emb[1].float().sum().backward()
    assert model.vocab_legacy.grad.count_nonzero() == 0 and model.vocab_switch.grad is not None
    opt.step()
    assert model.vocab_legacy in opt.state
    torch.testing.assert_close(model.vocab_legacy, legacy_before * (1 - 1e-2 * 0.1))

    model = bf16_model(num_hidden_layers=1)
    model.p0 = MasterLinear(c.hidden_size, c.hidden_size, torch.bfloat16, bias=True)
    model.p1 = MasterLinear(c.hidden_size, c.hidden_size, torch.bfloat16, bias=True)
    x0 = torch.randn(1, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    x1 = torch.randn(1, c.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    with model.step_weight_cache(direct_grad_accum=True):
        both = torch.cat((model.p0(x0), model.p1(x1)), dim=0)
        model.compute_head_stats(both, [1, 2])[2][1].backward()
    assert model.p0.weight.grad.count_nonzero() == model.p0.bias.grad.count_nonzero() == 0
    assert model.p1.weight.grad is not None and model.p1.bias.grad is not None

    # 4. GDN empty batch with hidden_size != H*D, 1e38 padding, non-grad x + None init, and validation.
    wide = QuestraModel(QuestraConfig.tiny(
        num_hidden_layers=1, hidden_size=24, num_attention_heads=4, num_key_value_heads=2,
        head_dim=4, compute_dtype="bfloat16"))
    gdn = wide.layers[0].gdn
    layer = wide.layers[0]
    pad_x = torch.full((2, 2, 24), 1e38, dtype=torch.float32, requires_grad=True)
    with wide.step_weight_cache(direct_grad_accum=True):
        gout, _ = gdn(pad_x, torch.zeros((2, 2), dtype=torch.long), None, "reference", seq_lengths=[0, 0])
        assert gout.shape == (2, 2, 16) and torch.isfinite(gout).all()
        proj = layer.o_proj(gout.reshape(-1, 16))
        proj.float().sum().backward()
    assert torch.isfinite(pad_x.grad).all() and pad_x.grad.count_nonzero() == 0
    assert all(p.grad is None for p in gdn.parameters())
    assert layer.o_proj.weight.grad.count_nonzero() == 0
    wide.zero_grad(set_to_none=True)

    with wide.step_weight_cache(direct_grad_accum=True):
        gout0, _ = gdn(pad_x[:, :0], torch.zeros((2, 0), dtype=torch.long), None, "reference")
        assert gout0.shape == (2, 0, 16)
        layer.o_proj(gout0.reshape(-1, 16)).float().sum().backward()
    assert all(p.grad is None for p in wide.parameters())

    with wide.step_weight_cache(direct_grad_accum=True):
        nograd_x = torch.zeros((2, 2, 24), dtype=torch.bfloat16, requires_grad=False)
        gout2, _ = gdn(nograd_x, torch.zeros((2, 2), dtype=torch.long), None, "reference", seq_lengths=[0, 0])
        gout2.float().sum().backward()
    assert all(p.grad is None for p in wide.parameters())

    with pytest.raises(ValueError):
        gdn(torch.zeros((2, 2, 20)), torch.zeros((2, 2), dtype=torch.long), None, "reference", seq_lengths=[0, 0])
    with pytest.raises((ValueError, TypeError)):
        gdn(torch.zeros((2, 2, 24)), torch.full((2, 2), -1, dtype=torch.long), None, "reference", seq_lengths=[0, 0])
    with pytest.raises((ValueError, TypeError)):
        gdn(torch.zeros((2, 2, 24)), torch.zeros((2, 2), dtype=torch.float32), None, "reference", seq_lengths=[0, 0])

    # 5. Mismatched supervision mask shape must fail even when all entries are False.
    stats = wide.compute_head_stats(torch.randn(2, 24, dtype=torch.bfloat16), [1, 2])
    for fn in (world_vdoc_nll, self_vself_nll):
        with pytest.raises(ValueError, match="mask shape"):
            fn(stats, torch.tensor([False]))
        with pytest.raises(ValueError, match="mask shape"):
            fn(stats, torch.tensor([True]))


def test_m1_review_round3_o1_stamp_cost_and_partial_gdn_padding(monkeypatch):
    from questra_core import model as model_mod
    from questra_core.protocol import EventKind, ProtocolEvent
    from questra_core.protocol import compile_model_events

    # 1. Per-read stamp recording must be O(1), not O(N) over all tracked parameters.
    deep_cfg = QuestraConfig.tiny(
        num_hidden_layers=28, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        v_doc_size=32, plain_vocab_size=24, head_chunk_size=16,
        r_qo=4, r_mod=4, r_gdn_gate=4, compute_dtype="bfloat16",
    )
    deep = QuestraModel(deep_cfg)
    deep.set_gradient_checkpointing(True)
    seq = compile_model_events((
        ProtocolEvent(EventKind.WORLD_WRITE, (1, 2)),
        ProtocolEvent(EventKind.SWITCH_TO_SELF),
        ProtocolEvent(EventKind.SELF_WRITE, (3,)),
        ProtocolEvent(EventKind.SWITCH_TO_WORLD),
        ProtocolEvent(EventKind.WORLD_WRITE, (4,)),
    ), deep_cfg, is_doc_end=True)

    calls = 0
    orig_stamp = model_mod._StepWeightCache._stamp

    def counted_stamp(param):
        nonlocal calls
        calls += 1
        return orig_stamp(param)

    monkeypatch.setattr(model_mod._StepWeightCache, "_stamp", staticmethod(counted_stamp))
    with deep.step_weight_cache(direct_grad_accum=True):
        for _ in range(5):
            out = deep.forward_sequence(seq, backend="reference", gradient_checkpointing=True)
            stats = deep.compute_head_stats(out.g_hidden, seq.target_ids)
        loss = (stats[0] - stats[2]).sum()
        loss.backward()
    # Previously > 6.9M O(N^2) stamp checks; O(1) per op + 1 exit scan stays well below 20k.
    assert calls < 20_000

    # Nested step_weight_cache scopes must only run full verify() once at the outermost exit.
    verify_calls = 0
    orig_verify = model_mod._StepWeightCache.verify

    def counted_verify(self):
        nonlocal verify_calls
        verify_calls += 1
        return orig_verify(self)

    monkeypatch.setattr(model_mod._StepWeightCache, "verify", counted_verify)
    with deep.step_weight_cache(direct_grad_accum=True):
        _ = deep.layers[0].q_proj(torch.randn(2, 16, dtype=torch.bfloat16))
        for _ in range(5):
            with deep.step_weight_cache(direct_grad_accum=True):
                _ = deep.layers[1].q_proj(torch.randn(2, 16, dtype=torch.bfloat16))
    assert verify_calls == 1

    # Empty embed_tokens and all-zero GDN with hooks in direct mode must never pass None to hooks.
    hook_model = bf16_model(num_hidden_layers=1)
    hook_seen = []
    for name, p in hook_model.named_parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=name: (hook_seen.append((n, g)), g * 1)[1])
    with hook_model.step_weight_cache(direct_grad_accum=True):
        hook_model.embed_tokens(torch.empty(0, dtype=torch.long)).float().sum().backward()
        gout, _ = hook_model.layers[0].gdn(
            torch.zeros(2, 2, hook_model.config.hidden_size, dtype=torch.bfloat16),
            torch.ones(2, 2, dtype=torch.long), None, "reference", seq_lengths=[0, 0],
        )
        gout.float().sum().backward()
    assert hook_seen == []
    assert all(p.grad is None for p in hook_model.parameters())

    # Switch VJPs must cancel in FP32 before rounding the shared hidden gradient.
    from questra_core.ops.split_vocab_head import split_vocab_head_stats
    h1 = torch.ones((4, 16), dtype=torch.bfloat16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    el = torch.zeros((8, 16), dtype=torch.float32, requires_grad=True)
    es = torch.tensor([[1.0] * 16, [1.0078125] * 16], dtype=torch.float32, requires_grad=True)
    ba = torch.zeros((), dtype=torch.float32, requires_grad=True)
    bb = torch.zeros((), dtype=torch.float32, requires_grad=True)
    tids = torch.full((4,), -100, dtype=torch.long)
    ga = torch.full((4,), 1.0000001192092896, dtype=torch.float32)
    gb = torch.full((4,), -0.9922481775283813, dtype=torch.float32)
    s_std = split_vocab_head_stats(h1, el, es, ba, bb, tids, plain_vocab_size=6, direct_grad_accum=False)
    ((s_std[3] * ga).sum() + (s_std[4] * gb).sum()).backward()
    s_dir = split_vocab_head_stats(
        h2, el.detach().requires_grad_(True), es.detach().requires_grad_(True),
        ba.detach().requires_grad_(True), bb.detach().requires_grad_(True),
        tids, plain_vocab_size=6, direct_grad_accum=True,
    )
    ((s_dir[3] * ga).sum() + (s_dir[4] * gb).sum()).backward()
    expected_dh = (torch.stack((ga, gb), dim=1) @ es.detach()).bfloat16()
    assert torch.equal(h1.grad, expected_dh)
    assert torch.equal(h2.grad, expected_dh)

    # Partial autograd.grad(..., (h,)) in direct mode must not write parameter grads or fire hooks,
    # and an aborted upstream backward must not corrupt subsequent backward passes.
    part_m = bf16_model(num_hidden_layers=1)
    hook_log = []
    for name, p in part_m.named_parameters():
        if p.requires_grad:
            p.register_hook(lambda g, n=name: (hook_log.append(("pre", n)), g * 1)[1])
            p.register_post_accumulate_grad_hook(lambda param, n=name: hook_log.append(("post", n)))

    class _Boom(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t.view_as(t)

        @staticmethod
        def backward(ctx, dy):
            raise RuntimeError("boom after linear backward")

    with part_m.step_weight_cache(direct_grad_accum=True):
        emb = part_m.embed_tokens(part_m.ints([1, part_m.config.to_self_token_id]))
        hid = part_m.layers[0].o_proj(emb)
        st = part_m.compute_head_stats(hid, [2, part_m.config.to_world_token_id])
        total_st = sum(t.sum() for t in st)
        (dhid,) = torch.autograd.grad(total_st, (hid,), retain_graph=True)
        assert dhid.shape == hid.shape
        assert hook_log == []
        assert all(p.grad is None for p in part_m.parameters())

        # Now full backward on the retained graph must compute exact 1x parameter gradients.
        total_st.backward()
        assert hook_log != []
        saved_w_grad = part_m.layers[0].o_proj.weight.grad.clone()

        # Aborted backward after linear backward must leave zero stale state for the next run.
        part_m.zero_grad(set_to_none=True)
        hook_log.clear()
        x_in = torch.ones((2, part_m.config.hidden_size), dtype=torch.bfloat16, requires_grad=True)
        with pytest.raises(RuntimeError, match="boom"):
            part_m.layers[0].o_proj(_Boom.apply(x_in)).float().sum().backward()
        part_m.zero_grad(set_to_none=True)
        hook_log.clear()
        emb2 = part_m.embed_tokens(part_m.ints([1, part_m.config.to_self_token_id]))
        hid2 = part_m.layers[0].o_proj(emb2)
        sum(t.sum() for t in part_m.compute_head_stats(hid2, [2, part_m.config.to_world_token_id])).backward()
        assert torch.equal(part_m.layers[0].o_proj.weight.grad, saved_w_grad)
        assert ("pre", "layers.0.o_proj.weight") in hook_log
        assert ("post", "layers.0.o_proj.weight") in hook_log

    # Exit verification must still catch weight mutation without any subsequent read.
    with pytest.raises(RuntimeError, match="parameter changed during step_weight_cache"):
        with deep.step_weight_cache(direct_grad_accum=True):
            _ = deep.layers[0].q_proj(torch.randn(2, 16, dtype=torch.bfloat16))
            with torch.no_grad():
                deep.layers[0].q_proj.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="parameter changed during step_weight_cache"):
        with deep.step_weight_cache(direct_grad_accum=True):
            _ = deep.layers[0].q_proj(torch.randn(2, 16, dtype=torch.bfloat16))
            deep.layers[0].q_proj.weight.data = torch.zeros_like(deep.layers[0].q_proj.weight)

    # 2. Partial-batch GDN padding rows containing 1e38 must not poison outputs or gradients.
    for dtype_name in ("float32", "bfloat16"):
        cfg = QuestraConfig.tiny(compute_dtype=dtype_name)
        torch.manual_seed(17)
        gdn_pad = QuestraModel(cfg).layers[0].gdn
        for p in gdn_pad.parameters():
            with torch.no_grad():
                p.uniform_(-0.2, 0.2)
        gdn_clean = copy.deepcopy(gdn_pad)
        dt = torch.tensor([[1, 2], [1, 5]], dtype=torch.long)

        x_clean = torch.randn(2, 2, cfg.hidden_size, dtype=cfg.torch_dtype)
        x_clean_in = x_clean.clone()
        x_clean_in[1, 1].zero_()
        x_clean_in.requires_grad_(True)
        out_ref, state_ref = gdn_clean(x_clean_in, dt, None, "reference", seq_lengths=[2, 1])
        (out_ref[0].float().sum() + out_ref[1, 0].float().sum() + state_ref.float().sum()).backward()

        x_huge = x_clean.clone()
        x_huge[1, 1].fill_(torch.tensor(1e38, dtype=torch.float32).to(cfg.torch_dtype)
                           if cfg.torch_dtype == torch.float32 else torch.finfo(torch.bfloat16).max)
        x_huge.requires_grad_(True)
        out_got, state_got = gdn_pad(x_huge, dt, None, "reference", seq_lengths=[2, 1])
        assert torch.isfinite(out_got).all()
        assert torch.count_nonzero(out_got[1, 1]) == 0
        assert torch.equal(out_got[0], out_ref[0])
        assert torch.equal(out_got[1, 0], out_ref[1, 0])
        assert torch.equal(state_got, state_ref)
        (out_got[0].float().sum() + out_got[1, 0].float().sum() + state_got.float().sum()).backward()
        assert torch.isfinite(x_huge.grad).all()
        assert torch.count_nonzero(x_huge.grad[1, 1]) == 0
        assert torch.equal(x_huge.grad, x_clean_in.grad)
        for (name, p_got), (_, p_ref) in zip(gdn_pad.named_parameters(), gdn_clean.named_parameters()):
            if p_ref.grad is None:
                assert p_got.grad is None, name
            else:
                assert p_got.grad is not None and torch.isfinite(p_got.grad).all(), name
                assert torch.equal(p_got.grad, p_ref.grad), name
