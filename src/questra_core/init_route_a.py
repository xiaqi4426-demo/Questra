"""Verified HF Qwen3 import and deterministic route A initialization."""
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .model import QuestraModel


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_base_model_files(base_dir, c01_lock_path, *, require_weights=True):
    root = Path(base_dir)
    lock = json.loads(Path(c01_lock_path).read_text())
    base = lock["base_model"]
    index_name = "model.safetensors.index.json"
    if (root / index_name).exists() and index_name not in base["files"]:
        raise ValueError("unregistered weight index: model.safetensors.index.json")
    verified, skipped = {}, []
    for name, expected in base["files"].items():
        path = _base_file(root, name)
        if name.endswith(".safetensors") and not require_weights and not path.exists():
            skipped.append(name)
            continue
        if not path.is_file():
            raise ValueError(f"missing base model file: {name}")
        if path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"base file size mismatch: {name}")
        digest = file_sha256(path)
        if digest != expected["sha256"]:
            raise ValueError(f"base file SHA-256 mismatch: {name}")
        verified[name] = digest
    mode = "sharded" if index_name in base["files"] else "single"
    weights = (sorted(set(_weight_map(root).values())) if mode == "sharded"
               else ["model.safetensors"])
    if not set(weights) <= base["files"].keys():
        raise ValueError("weight source is not registered in C01 lock")
    return dict(base_model=base, files_sha256=verified, verified_files=sorted(verified),
                skipped_files=skipped, weight_loading_mode=mode, verified_weight_files=weights,
                weights_verified=bool(weights) and set(weights) <= verified.keys())


def _base_file(root, name):
    path = root / name
    if Path(name).name != name or path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError(f"base model file must be directly inside base_dir: {name}")
    return path


def _weight_map(root):
    mapping = json.loads(_base_file(root, "model.safetensors.index.json").read_text())["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("weight_map must be a nonempty object")
    for filename in mapping.values():
        _base_file(root, filename)
        if not filename.endswith(".safetensors"):
            raise ValueError("weight shard must be a safetensors file")
    return mapping


def load_hf_qwen3_state_dict(base_dir, *, verified_weight_files=None, weight_loading_mode=None):
    root = Path(base_dir)
    index = root / "model.safetensors.index.json"
    if verified_weight_files is not None:
        weights = set(verified_weight_files)
        if weight_loading_mode not in ("single", "sharded") or not weights:
            raise ValueError("verified weights require an explicit single/sharded loading mode")
        if weight_loading_mode == "single" and (weights != {"model.safetensors"} or index.exists()):
            raise ValueError("single weights have an unverified index or invalid file list")
        mapping = _weight_map(root) if weight_loading_mode == "sharded" else None
        if mapping is not None and set(mapping.values()) != weights:
            raise ValueError("weight_map differs from verified weight files")
        if {p.name for p in root.glob("*.safetensors")} != weights:
            raise ValueError("directory contains missing or unverified weight sources")
        for filename in weights:
            _base_file(root, filename)
    else:
        if weight_loading_mode is not None:
            raise ValueError("loading mode requires verified weight files")
        if index.exists() and (root / "model.safetensors").exists():
            raise ValueError("ambiguous single and sharded weights; provide a verified weight file list")
        mapping = _weight_map(root) if index.exists() else None
    if mapping is not None:
        result = {}
        for filename in sorted(set(mapping.values())):
            path = _base_file(root, filename)
            for key, value in load_file(path, device="cpu").items():
                if key not in mapping or mapping[key] != filename or key in result:
                    raise ValueError(f"invalid/duplicate shard tensor: {key}")
                result[key] = value.float()
        if set(result) != set(mapping):
            raise ValueError("missing tensor in sharded HF weights")
        return result
    return {k: v.float() for k, v in load_file(_base_file(root, "model.safetensors"), device="cpu").items()}


BOUNDARY_TOKENS = ("<|im_start|>", "<|im_end|>", "<|fim_prefix|>", "<|fim_middle|>")


def resolve_boundary_token_ids(tokenizer_path):
    rows = json.loads(Path(tokenizer_path).read_text())["added_tokens"]
    ids = []
    for token in BOUNDARY_TOKENS:
        matches = [row["id"] for row in rows if row["content"] == token]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one base tokenizer entry for {token}")
        ids.append(matches[0])
    return tuple(ids)


def initialize_route_a_from_qwen3(base_state_dict, config, *, boundary_token_ids, seed=20261205):
    boundary_token_ids = tuple(boundary_token_ids)
    if (len(boundary_token_ids) != len(BOUNDARY_TOKENS)
            or any(type(idx) is not int or not 0 <= idx < config.v_doc_size for idx in boundary_token_ids)
            or len(set(boundary_token_ids)) != len(BOUNDARY_TOKENS)):
        raise ValueError("expected four distinct boundary token IDs within E_legacy")
    if config.hidden_size < 2:
        raise ValueError("two orthogonal switch embeddings require hidden_size >= 2")
    if config.gate_route != "route_a":
        raise ValueError("route A initializer requires gate_route=route_a")
    # Constructing the model must not advance the caller's global random stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = QuestraModel(config)
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def source(name, shape):
        if name not in base_state_dict:
            raise ValueError(f"missing HF tensor: {name}")
        value = base_state_dict[name]
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"HF tensor shape mismatch for {name}: {tuple(value.shape)} != {tuple(shape)}")
        return value.detach().to(device="cpu", dtype=torch.float32)

    def normal(param, std=0.02):
        param.normal_(mean=0, std=float(std), generator=rng)

    with torch.no_grad():
        embed = source("model.embed_tokens.weight", (config.vocab_size, config.hidden_size))
        if "lm_head.weight" in base_state_dict:
            head = source("lm_head.weight", embed.shape)
            if not torch.equal(head, embed):
                raise ValueError("HF lm_head and embed_tokens must be tied (equal values)")
        model.vocab_legacy.copy_(embed[:config.v_doc_size])
        model.vocab_reserved.copy_(embed[config.v_doc_size + 2:])
        row_norms = model.vocab_legacy.norm(dim=-1)
        n_boundary = row_norms[list(boundary_token_ids)].quantile(0.5)
        if not bool(torch.isfinite(n_boundary)) or n_boundary <= 0:
            raise ValueError("boundary token median norm must be finite and positive")
        switches = torch.randn(2, config.hidden_size, generator=rng, dtype=torch.float32)
        switches[0] /= switches[0].norm()
        switches[1] -= switches[1].dot(switches[0]) * switches[0]
        switches[1] /= switches[1].norm()
        model.vocab_switch.copy_(switches * n_boundary)
        model.b_to_self.zero_()
        model.b_to_world.zero_()
        model.e_pred.zero_()
        model.e_mode[0].zero_()
        sigma_mode = 0.075 * row_norms.quantile(0.5) / math.sqrt(config.hidden_size)
        if not bool(torch.isfinite(sigma_mode)) or sigma_mode <= 0:
            raise ValueError("legacy median row RMS must be finite and positive")
        normal(model.e_mode[1], sigma_mode)
        model.self_mod_norm.weight.fill_(1)
        model.final_norm.weight.copy_(source("model.norm.weight", model.final_norm.weight.shape))
        h = config.num_attention_heads
        if h == 1:
            rates = torch.tensor([-math.log(0.95)], dtype=torch.float64)
        else:
            ratio = (-math.log(0.995)) / (-math.log(0.90))
            rates = (-math.log(0.90)) * ratio ** (torch.arange(h, dtype=torch.float64) / (h - 1))
        bias = torch.log(torch.expm1(rates)).float()
        for i, layer in enumerate(model.layers):
            prefix = f"model.layers.{i}."
            for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                target = getattr(layer, name).weight
                target.copy_(source(prefix + f"self_attn.{name}.weight", target.shape))
            for name in ("gate_proj", "up_proj", "down_proj"):
                target = getattr(layer, name).weight
                target.copy_(source(prefix + f"mlp.{name}.weight", target.shape))
            for name in ("input_layernorm", "post_attention_layernorm"):
                target = getattr(layer, name).weight
                target.copy_(source(prefix + f"{name}.weight", target.shape))
            for name in ("q_proj", "k_proj", "v_proj"):
                # Independent Parameter objects and allocations; never bind a backbone tensor.
                getattr(layer.gdn, name).weight.copy_(getattr(layer, name).weight.clone())
            g = layer.gdn
            g.A_log.zero_()
            g.rho_proj.weight.zero_()
            g.dt_bias.copy_(bias)
            g.kappa.zero_()
            g.eta_proj.weight.zero_()
            g.eta_proj.bias.fill_(-math.log(9))
            g.out_norm.weight.fill_(1)
            normal(g.out_gate_down.weight)
            g.out_gate_up.weight.zero_()
            g.alpha_gg.zero_()
            for path in ("gs", "sw"):
                if getattr(layer, f"{path}_q_a") is None:
                    continue
                for factor in ("q_a", "o_a"):
                    normal(getattr(layer, f"{path}_{factor}").weight)
                for factor in ("q_b", "o_b"):
                    getattr(layer, f"{path}_{factor}").weight.zero_()
                getattr(layer, f"{path}_gate_w").zero_()
                getattr(layer, f"{path}_gate_b").zero_()
            for path in ("gs", "gw", "ss", "sw"):
                value = getattr(layer, f"{path}_event_bias")
                if value is not None:
                    value.zero_()
            normal(layer.mod.down.weight)
            layer.mod.up.weight.zero_()
            layer.mod.gate_w.zero_()
            layer.mod.gate_b.zero_()
    metadata = dict(seed=seed, boundary_token_ids=dict(zip(BOUNDARY_TOKENS, boundary_token_ids)),
                    n_boundary=float(n_boundary), sigma_mode=float(sigma_mode),
                    eos_norm_diagnostic=float(embed[config.eos_token_id].norm()),
                    gdn_init_rho=rates.neg().exp().tolist(), gate_route="route_a")
    return model, metadata


def clone_with_open_gates(model, *, seed=20261206):
    clone = copy.deepcopy(model)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for layer in clone.layers:
            for path in ("gs", "sw"):
                bias = getattr(layer, f"{path}_gate_b")
                if bias is None:
                    continue
                bias.fill_(0.3)
                for factor in ("q_b", "o_b"):
                    param = getattr(layer, f"{path}_{factor}").weight
                    param.copy_(torch.randn(param.shape, generator=rng).to(param.device) * 0.05)
            layer.gdn.alpha_gg.fill_(0.3)
            for param in (layer.gdn.out_gate_up.weight, layer.mod.up.weight):
                param.copy_(torch.randn(param.shape, generator=rng).to(param.device) * 0.05)
    return clone
