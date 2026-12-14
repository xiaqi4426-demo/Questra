"""Checkpoint parity across layer identity, gradient paths and ambient autocast."""
import copy
from dataclasses import asdict

import pytest
import torch

import questra_core.model as model_module
from questra_core.init_route_a import clone_with_open_gates
from questra_core.protocol import compile_autonomous_trajectory
from questra_core.state_machine import init_cut_state, compute_g, commit_token
from test_model_and_init import make_model, remap_seq


@pytest.fixture(autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def trajectory(with_self):
    return remap_seq(compile_autonomous_trajectory(
        [[1, 2], [3, 4], [7, 8]], is_doc_end=True,
        insertions=([dict(after_unit_id=0, self_token_ids=[5, 6]),
                     dict(after_unit_id=1, self_token_ids=[9, 10])] if with_self else [])))


def states_for(model):
    c = model.config
    gen = torch.Generator().manual_seed(103)
    return tuple((torch.randn(c.num_attention_heads, c.head_dim, c.head_dim, generator=gen) * .2
                  + i * .03).requires_grad_() for i in range(c.num_hidden_layers))


def tensors(out):
    return [out.g_hidden, out.self_top_h, *out.final_gdn_states,
            *(x for kv in out.world_kv + out.self_kv for x in kv)]


def compare_grads(left, right):
    assert left.keys() == right.keys()
    for name, a in left.items():
        b = right[name]
        assert (a.grad is None) == (b.grad is None), name
        if a.grad is not None:
            torch.testing.assert_close(a.grad, b.grad, atol=2e-7, rtol=2e-6, msg=name)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("with_self", [False, True])
@pytest.mark.parametrize("loss_kind", ["late_world", "final_state"])
def test_forward_all_parameter_and_initial_state_gradients(dtype, opened, with_self, loss_kind):
    plain = make_model(num_hidden_layers=4, compute_dtype=dtype)
    if opened:
        plain = clone_with_open_gates(plain)
    checked = copy.deepcopy(plain)
    # HF fixture and open-gate fixture generate independent values for each layer.
    assert all(not torch.equal(plain.layers[i].q_proj.weight, plain.layers[i + 1].q_proj.weight)
               for i in range(3))
    seq = trajectory(with_self)
    metadata = copy.deepcopy(asdict(seq))
    initial = states_for(plain)
    other_initial = tuple(s.detach().clone().requires_grad_() for s in initial)
    a = plain.forward_sequence(seq, initial_gdn_states=initial, backend="reference", gradient_checkpointing=False)
    b = checked.forward_sequence(seq, initial_gdn_states=other_initial, backend="reference", gradient_checkpointing=True)
    assert a.layer_hiddens is b.layer_hiddens is None
    for x, y in zip(tensors(a), tensors(b)):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    snapshots = [x.detach().clone() for x in tensors(b)]
    if with_self:
        a.self_top_h.retain_grad()
        b.self_top_h.retain_grad()
    for out in (a, b):
        if loss_kind == "late_world":
            # Only the final World token and EOS: gradients must reach older Self.
            logits = (plain if out is a else checked).compute_vdoc_logits(out.g_hidden[-2:])
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(seq.target_ids[-2:]))
        else:
            loss = sum((i + 1) * s.square().sum() for i, s in enumerate(out.final_gdn_states))
        loss.backward()
    compare_grads(dict(plain.named_parameters()), dict(checked.named_parameters()))
    compare_grads(dict(enumerate(initial)), dict(enumerate(other_initial)))
    assert asdict(seq) == metadata
    for x, snapshot in zip(tensors(b), snapshots):
        torch.testing.assert_close(x, snapshot, atol=0, rtol=0)
    assert all(k.shape[0] == len(seq.world_birth) for k, _ in b.world_kv)
    assert all(k.shape[0] == len(seq.self_birth) for k, _ in b.self_kv)
    if opened:
        assert all(s.grad is not None and s.grad.abs().sum() > 0 for s in initial)
        grads = [layer.q_proj.weight.grad for layer in plain.layers]
        assert all(g is not None for g in grads)
        assert all(not torch.equal(grads[i], grads[i + 1]) for i in range(3))
        if with_self:
            assert plain.vocab_legacy.grad[5:7].abs().sum() > 0
            assert a.self_top_h.grad is not None and a.self_top_h.grad.abs().sum() > 0
            torch.testing.assert_close(a.self_top_h.grad, b.self_top_h.grad, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_outer_autocast_does_not_change_forward_or_recompute(dtype):
    plain = clone_with_open_gates(make_model(compute_dtype=dtype))
    checked = copy.deepcopy(plain)
    seq = trajectory(True)
    a = plain.forward_sequence(seq, gradient_checkpointing=False)
    a.g_hidden.float().square().sum().backward()
    # Caller autocast covers forward; recomputation must replay the explicit dtype.
    with torch.autocast("cpu", dtype=torch.bfloat16):
        b = checked.forward_sequence(seq, gradient_checkpointing=True)
        loss = b.g_hidden.float().square().sum()
    loss.backward()
    assert a.g_hidden.dtype == b.g_hidden.dtype == getattr(torch, dtype)
    for x, y in zip(tensors(a), tensors(b)):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    compare_grads(dict(plain.named_parameters()), dict(checked.named_parameters()))


def test_switch_override_short_content_and_no_grad_skip(monkeypatch):
    model = make_model()
    seq = trajectory(True)
    assert not model.gradient_checkpointing
    model.set_gradient_checkpointing(True)
    calls = []
    real_checkpoint = model_module.checkpoint

    def record(function, layer, *args, **kwargs):
        calls.append((function.__name__, layer))
        assert kwargs["use_reentrant"] is False
        return real_checkpoint(function, layer, *args, **kwargs)

    monkeypatch.setattr(model_module, "checkpoint", record)
    model.forward_sequence(seq)
    assert [layer for name, layer in calls if name == "_g_layer"] == list(model.layers)
    calls.clear()
    model.forward_sequence(seq, gradient_checkpointing=False)
    assert calls == []
    with torch.no_grad():
        model.forward_sequence(seq)
    assert calls == []
    wkv, full = model.content_stream(seq.world_token_ids, seq.world_birth)
    _, short = model.content_stream(seq.world_token_ids, seq.world_birth, return_layer_inputs=False)
    assert len(full) == 4 and len(short) == 1
    torch.testing.assert_close(full[-1], short[-1])
    calls.clear()
    model.content_stream([], [], is_self=True, world_kv=wkv, world_birth=seq.world_birth, world_end=[])
    assert calls == []
    # One World token without EOS has no G cuts.
    empty_g = remap_seq(compile_autonomous_trajectory([[1]], is_doc_end=False, insertions=[]))
    out = model.forward_sequence(empty_g)
    assert out.g_hidden.shape[0] == 0
    assert not any(name == "_g_layer" for name, _ in calls)


def test_state_machine_keeps_full_inputs_and_recompute_is_read_only():
    model = clone_with_open_gates(make_model())
    model.set_gradient_checkpointing(True)
    state = init_cut_state(model, 1)
    state = commit_token(model, compute_g(model, state), model.config.to_self_token_id, kind="to_self")
    state = commit_token(model, compute_g(model, state), 5, kind="self")
    state = commit_token(model, compute_g(model, state), model.config.to_world_token_id, kind="to_world")
    clocks = (state.clock, state.last_g_clock, state.world_birth_clocks.copy(), state.self_birth_clocks.copy())
    kvs = [x.detach().clone() for kv in state.world_kv + state.self_kv for x in kv]
    result = compute_g(model, state)
    result.g_hidden[0, 0].backward()
    assert len(state.world_layer_inputs) == len(state.self_layer_inputs) == 4
    assert (state.clock, state.last_g_clock, state.world_birth_clocks, state.self_birth_clocks) == clocks
    for x, saved in zip((x for kv in state.world_kv + state.self_kv for x in kv), kvs):
        torch.testing.assert_close(x, saved, atol=0, rtol=0)
