"""Architecture v0.4 and the explicit arithmetic contract for model bundles."""
from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

import torch
from .ops.gdn import gdn_numerics_spec


@dataclass
class QuestraConfig:
    version: str = "v0.4"
    num_hidden_layers: int = 28
    hidden_size: int = 2048
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    vocab_size: int = 151936
    plain_vocab_size: int = 151643
    v_doc_size: int = 151669
    eos_token_id: int = 151643
    to_self_token_id: int = 151669
    to_world_token_id: int = 151670
    reserved_size: int = 265
    r_qo: int = 64
    r_mod: int = 32
    r_gdn_gate: int = 32
    num_event_buckets: int = 60
    bucket_spec_version: str = "v1.0-log4-60"
    gate_route: str = "route_a"
    enable_gs: bool = True
    enable_sw: bool = True
    enable_gdn: bool = True
    enable_self_mod: bool = True
    enable_event_bias: bool = True
    compute_dtype: str = "bfloat16"
    state_layout: str = "v_first"
    head_chunk_size: int = 16384

    def __post_init__(self):
        if self.version != "v0.4" or self.num_event_buckets != 60 or self.bucket_spec_version != "v1.0-log4-60":
            raise ValueError("unsupported architecture or bucket specification")
        if self.compute_dtype not in ("float32", "bfloat16") or self.state_layout != "v_first":
            raise ValueError("compute_dtype must be float32/bfloat16 and state_layout v_first")
        if self.gate_route not in ("route_a", "route_b"):
            raise ValueError("unknown gate route")
        if self.attention_bias or not self.tie_word_embeddings:
            raise ValueError("v0.4 requires bias-free attention and tied vocabulary")
        if not (0 < self.plain_vocab_size <= self.eos_token_id < self.v_doc_size
                and self.to_self_token_id == self.v_doc_size
                and self.to_world_token_id == self.v_doc_size + 1
                and self.vocab_size == self.v_doc_size + 2 + self.reserved_size):
            raise ValueError("invalid three-segment vocabulary")
        if self.reserved_size < 0:
            raise ValueError("reserved_size must be nonnegative")
        if self.head_dim % 2 or self.num_key_value_heads < 1 or self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("RoPE needs even head_dim; Q heads must be divisible by KV heads")
        for name in ("num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
                     "head_dim", "intermediate_size", "r_qo", "r_mod", "r_gdn_gate", "head_chunk_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")

    @property
    def torch_dtype(self):
        return getattr(torch, self.compute_dtype)

    def to_dict(self):
        return asdict(self)

    def to_json(self, path=None):
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            Path(path).write_text(text)
        return text

    @classmethod
    def from_dict(cls, data):
        return cls(**data)

    @classmethod
    def from_json(cls, path_or_json):
        raw = str(path_or_json)
        return cls.from_dict(json.loads(raw if raw.lstrip().startswith("{") else Path(raw).read_text()))

    @classmethod
    def from_qwen3_config(cls, path_or_dict, **overrides):
        data = path_or_dict if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
        names = {f.name for f in fields(cls)}
        return cls(**({k: v for k, v in data.items() if k in names} | overrides))

    @classmethod
    def tiny(cls, **overrides):
        args = dict(num_hidden_layers=4, hidden_size=16, num_attention_heads=4,
                    num_key_value_heads=2, head_dim=4, intermediate_size=32,
                    plain_vocab_size=17, v_doc_size=20, vocab_size=25, reserved_size=3,
                    eos_token_id=17, to_self_token_id=20, to_world_token_id=21,
                    r_qo=3, r_mod=3, r_gdn_gate=3, compute_dtype="float32")
        args.update(overrides)
        # Vocabulary sizes may be scaled independently of the default fixture.
        if "v_doc_size" in overrides:
            for name, value in (("to_self_token_id", args["v_doc_size"]),
                                ("to_world_token_id", args["v_doc_size"] + 1)):
                if name not in overrides:
                    args[name] = value
        if "vocab_size" not in overrides:
            args["vocab_size"] = args["v_doc_size"] + 2 + args["reserved_size"]
        elif "reserved_size" not in overrides:
            args["reserved_size"] = args["vocab_size"] - args["v_doc_size"] - 2
        if "plain_vocab_size" in overrides and "eos_token_id" not in overrides:
            args["eos_token_id"] = args["plain_vocab_size"]
        return cls(**args)


def build_numerics_spec(config, *, attn_backend, gdn_backend):
    dtype = config.compute_dtype
    gdn = ({"selection": "CUDA + fla -> fast; otherwise reference",
            "reference": gdn_numerics_spec("reference", config.torch_dtype),
            "fast": gdn_numerics_spec("fast", config.torch_dtype)} if gdn_backend == "auto"
           else gdn_numerics_spec(gdn_backend, config.torch_dtype))
    return dict(
        master_parameters="float32", residual_stream=dtype,
        backbone_linear=dict(operands=dtype, output=dtype, master_weight="float32"),
        rms_norm=dict(reduction="float32", normalized_cast=dtype, weight_cast=dtype, output=dtype),
        rope=dict(frequency_and_trigonometry="float32", cos_sin_cast=dtype, output=dtype,
                  pairing="front_half/back_half"),
        conditions=dict(e_pred_e_mode="float32", embedding_sum="float32", g_entry_cast=dtype,
                        dynamic_gate="float32", gate_times_attention="float32", before_o_proj_cast=dtype,
                        gdn_output_gate="float32", gdn_outer_gate="float32", before_residual_add_cast=dtype,
                        self_mod_gamma_beta_alpha="float32", before_ffn_cast=dtype),
        split_vocab_head=dict(projection_operands=dtype, projection_output=dtype,
                              logsumexp_and_backward_accumulation="float32",
                              switch_projection_cast_before_bias="float32", bias_add="float32",
                              statistics="float32"),
        attention=dict(backend=attn_backend, operands=dtype, score_softmax_value_reduction="float32",
                       event_bias_add="float32", output=dtype),
        gdn=dict(external_l2norm="float32", eta_log_rho="float32", state_layout=config.state_layout,
                 reference_kernel_operands="float32",
                 fast_kernel_operands=dtype if dtype == "bfloat16" else "bfloat16",
                 buffers=gdn),
    )
