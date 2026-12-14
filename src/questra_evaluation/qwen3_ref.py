"""Independent, eager PyTorch Qwen3 (HF 4.51.3 arithmetic) for T11.

No Questra attention, normalization or rotary implementation is imported here.
The input is an unbatched token sequence; projection weights remain FP32.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ReferenceOutput:
    layer_hiddens: tuple[torch.Tensor, ...]
    final_hidden: torch.Tensor
    full_logits: torch.Tensor
    vdoc_logits: torch.Tensor
    vdoc_log_probs: torch.Tensor


class ReferenceQwen3ForCausalLM(nn.Module):
    def __init__(self, base_state_dict, config, *, compute_dtype=None, attention_accum_fp32: bool = False):
        super().__init__()
        self.config = config
        self.compute_dtype = compute_dtype or config.torch_dtype
        self.attention_accum_fp32 = attention_accum_fp32
        # Buffers keep the reference read-only, movable to CUDA, and storage independent.
        self.keys = {}
        for i, (key, value) in enumerate(base_state_dict.items()):
            self.keys[key] = f"tensor_{i}"
            self.register_buffer(f"tensor_{i}", value.detach().float().clone())
        if "lm_head.weight" in self.keys:
            if not torch.equal(self.weight("lm_head.weight"), self.weight("model.embed_tokens.weight")):
                raise ValueError("Qwen3 reference requires tied output embeddings")

    def weight(self, name):
        return getattr(self, self.keys[name])

    def norm(self, x, name):
        normalized = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)
                                             + self.config.rms_norm_eps)).to(x.dtype)
        return normalized * self.weight(name).to(x.dtype)

    def linear(self, x, name):
        return F.linear(x.to(self.compute_dtype), self.weight(name).to(self.compute_dtype))

    def forward(self, input_ids):
        c = self.config
        ids = torch.as_tensor(input_ids, device=self.weight("model.embed_tokens.weight").device, dtype=torch.long)
        if ids.ndim != 1:
            raise ValueError("reference expects unbatched input_ids[N]")
        with torch.autocast(device_type=ids.device.type, enabled=False):
            x = F.embedding(ids, self.weight("model.embed_tokens.weight")).to(self.compute_dtype)
            hiddens = [x]
            positions = torch.arange(ids.numel(), device=ids.device).float()
            inverse = 1.0 / c.rope_theta ** (torch.arange(0, c.head_dim, 2, device=ids.device).float() / c.head_dim)
            angles = positions[:, None] * inverse[None, :]
            angles = torch.cat((angles, angles), dim=-1)[:, None, :]
            cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
            def rotary(t):
                left, right = t.chunk(2, dim=-1)
                return t * cos + torch.cat((-right, left), dim=-1) * sin
            mask = torch.ones(ids.numel(), ids.numel(), device=ids.device, dtype=torch.bool).triu(1)
            for i in range(c.num_hidden_layers):
                p = f"model.layers.{i}."
                z = self.norm(x, p + "input_layernorm.weight")
                q = self.linear(z, p + "self_attn.q_proj.weight").reshape(-1, c.num_attention_heads, c.head_dim)
                k = self.linear(z, p + "self_attn.k_proj.weight").reshape(-1, c.num_key_value_heads, c.head_dim)
                v = self.linear(z, p + "self_attn.v_proj.weight").reshape(-1, c.num_key_value_heads, c.head_dim)
                q = rotary(self.norm(q, p + "self_attn.q_norm.weight"))
                k = rotary(self.norm(k, p + "self_attn.k_norm.weight"))
                repeats = c.num_attention_heads // c.num_key_value_heads
                k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
                # Default: HF eager rounds scores and probabilities to compute dtype.
                # Opt-in: match Core's FP32 attention reductions, casting only output.
                aq, ak, av = (t.float() if self.attention_accum_fp32 else t for t in (q, k, v))
                scores = torch.matmul(aq.transpose(0, 1), ak.transpose(0, 1).transpose(-1, -2)) * c.head_dim ** -0.5
                probs = scores.masked_fill(mask, -torch.inf).softmax(-1, dtype=torch.float32).to(aq.dtype)
                out = torch.matmul(probs, av.transpose(0, 1)).to(q.dtype).transpose(0, 1).contiguous().flatten(1)
                x = x + self.linear(out, p + "self_attn.o_proj.weight")
                z = self.norm(x, p + "post_attention_layernorm.weight")
                ff = F.silu(self.linear(z, p + "mlp.gate_proj.weight")) * self.linear(z, p + "mlp.up_proj.weight")
                x = x + self.linear(ff, p + "mlp.down_proj.weight")
                hiddens.append(x)
            final = self.norm(x, "model.norm.weight")
            logits = self.linear(final, "model.embed_tokens.weight").float()
            vdoc = logits[:, :c.v_doc_size]
            return ReferenceOutput(tuple(hiddens), final, logits, vdoc, vdoc.log_softmax(-1))
