"""FP32 model bundles, published atomically only after the manifest is complete."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from .config import QuestraConfig, build_numerics_spec
from .init_route_a import file_sha256
from .model import QuestraModel


class BundleIntegrityError(ValueError):
    pass


def model_state_sha256(model):
    digest = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        # Include shape/dtype/name boundaries as well as every original byte.
        metadata = json.dumps([name, str(p.dtype), list(p.shape)], separators=(",", ":")).encode()
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        digest.update(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def save_model_bundle(bundle_dir, model, *, base_metadata, init_metadata, tokenizer_plain_path,
                      param_group_map, max_shard_bytes=None, attn_backend="auto", gdn_backend="auto"):
    for name, p in model.named_parameters():
        if p.dtype != torch.float32:
            raise ValueError(f"FP32 master parameter required before saving: {name} ({p.dtype})")
    if max_shard_bytes is not None and max_shard_bytes < 1:
        raise ValueError("max_shard_bytes must be positive")
    root = Path(bundle_dir)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"bundle destination must be absent or empty: {root}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent))
    try:
        (temporary / "weights").mkdir()
        _json(temporary / "config.json", model.config.to_dict())
        _json(temporary / "numerics.json", build_numerics_spec(model.config, attn_backend=attn_backend, gdn_backend=gdn_backend))
        _json(temporary / "init_metadata.json", init_metadata)
        _json(temporary / "param_group_map.json", param_group_map)
        shutil.copyfile(tokenizer_plain_path, temporary / "tokenizer_plain.json")
        # Safetensors owns the FP32 bytes; there is no reduced-precision model conversion.
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        shards, shard, size = [], {}, 0
        for name, value in sorted(state.items()):
            nbytes = value.numel() * value.element_size()
            if shard and max_shard_bytes is not None and size + nbytes > max_shard_bytes:
                shards.append(shard)
                shard, size = {}, 0
            shard[name] = value
            size += nbytes
        if shard:
            shards.append(shard)
        weights_files = []
        for i, shard in enumerate(shards):
            filename = ("model.safetensors" if len(shards) == 1
                        else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors")
            relative = f"weights/{filename}"
            save_file(shard, temporary / relative)
            weights_files.append(relative)
        files = sorted(p.relative_to(temporary).as_posix() for p in temporary.rglob("*") if p.is_file())
        hashes = {name: file_sha256(temporary / name) for name in files}
        manifest = dict(bundle_format_version="1.0", arch_version="v0.4", base_model=base_metadata,
                        tokenizer_plain_sha256=hashes["tokenizer_plain.json"], weights_files=weights_files,
                        files_sha256=hashes)
        manifest_tmp = temporary / "manifest.json.tmp"
        _json(manifest_tmp, manifest)
        os.replace(manifest_tmp, temporary / "manifest.json")
        if root.exists():
            root.rmdir()  # Only an empty, explicitly requested destination is accepted.
        os.replace(temporary, root)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def load_model_bundle(bundle_dir, *, strict_hash=True):
    root = Path(bundle_dir)
    try:
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file() or manifest_path.is_symlink():
            raise BundleIntegrityError("missing manifest.json (bundle is incomplete)")
        manifest = json.loads(manifest_path.read_text())
        if not isinstance(manifest, dict):
            raise BundleIntegrityError("manifest must be a JSON object")
        if manifest.get("bundle_format_version") != "1.0" or manifest.get("arch_version") != "v0.4":
            raise BundleIntegrityError("unsupported bundle_format_version or arch_version")
        hashes = manifest["files_sha256"]
        weights = manifest["weights_files"]
        required = {"config.json", "numerics.json", "init_metadata.json", "param_group_map.json", "tokenizer_plain.json"}
        if not isinstance(hashes, dict) or not isinstance(weights, list) or not weights or len(set(weights)) != len(weights):
            raise BundleIntegrityError("invalid files/weights manifest")
        if not required <= set(hashes) or not set(weights) <= set(hashes):
            raise BundleIntegrityError("manifest missing required files")
        if set(hashes) != required | set(weights):
            raise BundleIntegrityError("manifest registers unexpected files")
        if any(not name.startswith("weights/") or not name.endswith(".safetensors") for name in weights):
            raise BundleIntegrityError("invalid weights_files paths")
        for name in hashes:
            path = root / name
            if Path(name).is_absolute() or ".." in Path(name).parts or path.resolve().parent not in (root.resolve(), (root / "weights").resolve()):
                raise BundleIntegrityError(f"unsafe bundle file path: {name}")
            if not path.is_file() or path.is_symlink():
                raise BundleIntegrityError(f"missing/unsafe bundle file: {name}")
        actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if actual != set(hashes) | {"manifest.json"}:
            raise BundleIntegrityError("missing or unregistered bundle files")
        if strict_hash:
            for name, expected in hashes.items():
                if file_sha256(root / name) != expected:
                    raise BundleIntegrityError(f"SHA-256 mismatch: {name}")
        if manifest["tokenizer_plain_sha256"] != hashes["tokenizer_plain.json"]:
            raise BundleIntegrityError("tokenizer hash disagrees with file manifest")
        config = QuestraConfig.from_json(root / "config.json")
        tensors = {}
        for filename in weights:
            for name, value in load_file(root / filename, device="cpu").items():
                if name in tensors:
                    raise BundleIntegrityError(f"duplicate weight tensor: {name}")
                if value.dtype != torch.float32:
                    raise BundleIntegrityError(f"weight tensor is not FP32: {name}")
                tensors[name] = value
        model = QuestraModel(config)
        model.load_state_dict(tensors, strict=True)
        groups = json.loads((root / "param_group_map.json").read_text())
        for name in groups.get("frozen_parameters", []):
            if name not in dict(model.named_parameters()):
                raise BundleIntegrityError(f"unknown frozen parameter: {name}")
            dict(model.named_parameters())[name].requires_grad_(False)
        return model, manifest
    except BundleIntegrityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, SafetensorError) as exc:
        raise BundleIntegrityError(f"invalid model bundle: {exc}") from exc
