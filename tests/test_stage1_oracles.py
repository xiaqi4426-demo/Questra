import torch

from questra_core.init_route_a import clone_with_open_gates
from questra_core.ops.split_vocab_head import world_vdoc_nll
from questra_core.protocol import LossDomain
from questra_core.state_machine import commit_token, compute_g, fork_boundary_decision, init_cut_state
from test_model_and_init import example_seq, make_model


def test_route_a_first_world_loss_opens_gs_gdn_and_modulation():
    model = make_model()
    seq = example_seq()
    output = model.forward_sequence(seq, backend="reference")
    stats = model.compute_head_stats(output.g_hidden, seq.target_ids)
    world_rows = torch.tensor([domain == LossDomain.WORLD_VDOC for domain in seq.target_loss_domain])
    loss, _ = world_vdoc_nll(stats, world_rows)
    loss.backward()
    for index, layer in enumerate(model.layers):
        for name, param in (
            ("gs_gate_w", layer.gs_gate_w),
            ("gs_gate_b", layer.gs_gate_b),
            ("gdn.alpha_gg", layer.gdn.alpha_gg),
            ("mod.up.weight", layer.mod.up.weight),
        ):
            assert param.grad is not None and torch.isfinite(param.grad).all(), (index, name)
            assert param.grad.count_nonzero() > 0, (index, name)


@torch.no_grad()
def test_sibling_self_writes_leave_other_sibling_prediction_bit_identical():
    model = clone_with_open_gates(make_model())
    fork = fork_boundary_decision(model, init_cut_state(model, 1), 3)
    first_self = compute_g(model, fork.write_self_state, backend="reference")
    left = commit_token(model, first_self, 5, kind="self", backend="reference")
    expected = compute_g(model, left, backend="reference")
    expected_logits = model.compute_vdoc_logits(expected.g_hidden)
    right = commit_token(model, first_self, 9, kind="self", backend="reference")
    other = compute_g(model, right, backend="reference")
    assert not torch.equal(model.compute_vdoc_logits(other.g_hidden), expected_logits)
    actual = compute_g(model, left, backend="reference")
    assert torch.equal(model.compute_vdoc_logits(actual.g_hidden), expected_logits)
    for a, b in zip(actual.post_gdn_states, expected.post_gdn_states, strict=True):
        assert torch.equal(a, b)
