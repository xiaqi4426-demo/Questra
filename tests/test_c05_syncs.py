"""Check CUDA attention uses the supplied CPU visibility metadata."""

import pytest
import torch

from questra_core.ops.event_bias_attn import event_bias_attention
from test_event_bias_attn import requires_triton


@requires_triton
def test_triton_query_tiles_from_cpu_visibility(monkeypatch):
    q = torch.randn(131, 2, 16, device="cuda", requires_grad=True)
    k = torch.randn(4, 1, 16, device="cuda", requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    bias = torch.randn(2, 60, device="cuda", requires_grad=True)
    query_clock = torch.arange(131, device="cuda") + 4
    key_clock = torch.arange(4, device="cuda")
    end = torch.zeros_like(query_clock)
    end[0] = end[-1] = 4
    tensors = q, k, v, bias
    args = q, k, v, query_clock, key_clock, end, bias
    reference = event_bias_attention(*args, backend="fast", validate=False)
    upstream = torch.randn_like(reference)
    expected_grads = torch.autograd.grad(reference, tensors, upstream)

    def unexpected_nonzero(*args, **kwargs):
        pytest.fail("CUDA query tiles must come from CPU visibility")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "nonzero", unexpected_nonzero)
        actual = event_bias_attention(*args, backend="fast", validate=False, visible_rows=(0, 130))
        actual_grads = torch.autograd.grad(actual, tensors, upstream)

    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=0)
    for grad, expected in zip(actual_grads, expected_grads):
        torch.testing.assert_close(grad, expected, atol=1e-6, rtol=0)
