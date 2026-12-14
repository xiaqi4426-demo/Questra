"""Named AdamW state and durable, flat training checkpoints."""
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import warnings
import uuid

import torch
from safetensors.torch import load_file, save_file

from questra_core.config import QuestraConfig, build_numerics_spec
from questra_core.init_route_a import file_sha256
from questra_core.model import QuestraModel
from .param_groups import _checked_parameters, audit_param_groups


class CheckpointIntegrityError(ValueError):
    pass


def _jsonable(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _optimizer_layout(model, optimizer, param_groups):
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError("named optimizer checkpoints require AdamW")
    named = dict(sorted(_checked_parameters(model)))
    ids = {id(p): n for n, p in named.items()}
    if any(p.dtype != torch.float32 for p in named.values()):
        raise ValueError("FP32 master parameters required")

    def groups_layout(groups):
        result, seen = {}, set()
        for group in groups:
            group_name = group["name"]
            if group_name in result:
                raise ValueError("duplicate optimizer group name")
            names = []
            for p in group["params"]:
                name = ids.get(id(p))
                if name is None or name in seen or not p.requires_grad:
                    raise ValueError("foreign, duplicate or frozen optimizer parameter")
                names.append(name)
                seen.add(name)
            if "param_names" in group and list(group["param_names"]) != names:
                raise ValueError("optimizer param_names disagree with parameter identities")
            result[group_name] = sorted(names)
        if seen != {n for n, p in named.items() if p.requires_grad}:
            raise ValueError("optimizer parameter names do not cover all trainable parameters")
        return result

    layout = groups_layout(param_groups)
    if groups_layout(optimizer.param_groups) != layout:
        raise ValueError("optimizer and declared parameter group mappings disagree")
    if any(id(p) not in ids for p in optimizer.state):
        raise ValueError("foreign optimizer state")
    if any(p in optimizer.state for p in named.values() if not p.requires_grad):
        raise ValueError("frozen parameter has optimizer state")
    aliases = {n: ids[id(p)] for n, p in model.named_parameters(remove_duplicate=False)}
    return named, layout, aliases


def extract_optimizer_state_by_name(model, optimizer, param_groups):
    named, layout, aliases = _optimizer_layout(model, optimizer, param_groups)
    tensors, steps, uninitialized = {}, {}, []
    for name, p in named.items():
        if not p.requires_grad:
            continue
        state = optimizer.state.get(p, {})
        if not state:
            uninitialized.append(name)
            continue
        step = state["step"]
        number = float(step)
        if not math.isfinite(number) or number < 0 or not number.is_integer():
            raise ValueError(f"invalid AdamW step: {name}")
        steps[name] = int(number)
        group = next(g for g in optimizer.param_groups if name in layout[g["name"]])
        fields = ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if group.get("amsgrad") else [])
        if set(state) != {"step", *fields}:
            raise ValueError(f"unexpected AdamW state fields: {name}")
        for field in fields:
            tensor = state[field]
            if tensor.shape != p.shape or tensor.dtype != torch.float32:
                raise ValueError(f"invalid AdamW tensor shape/dtype: {name}/{field}")
            tensors[f"{name}__{field}"] = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
    options = {g["name"]: _jsonable({k: v for k, v in g.items()
                                    if k not in {"params", "param_names", "name"}})
               for g in optimizer.param_groups}
    meta = dict(optimizer="AdamW", canonical_param_names=list(named),
                param_steps=steps, uninitialized_params=uninitialized,
                frozen_params=[n for n, p in named.items() if not p.requires_grad],
                parameter_shapes={n: list(p.shape) for n, p in named.items()},
                parameter_dtypes={n: str(p.dtype) for n, p in named.items()},
                aliases=aliases, groups=layout, group_options=options)
    return tensors, meta


def load_optimizer_state_by_name(model, optimizer, param_groups, state_tensors, optimizer_meta):
    """Validate the entire snapshot before touching the live optimizer."""
    try:
        named, layout, aliases = _optimizer_layout(model, optimizer, param_groups)
        meta = optimizer_meta
        if (meta["optimizer"] != "AdamW" or meta["canonical_param_names"] != list(named)
                or meta["groups"] != layout or meta["aliases"] != aliases
                or meta["parameter_shapes"] != {n: list(p.shape) for n, p in named.items()}
                or meta["parameter_dtypes"] != {n: str(p.dtype) for n, p in named.items()}
                or meta["frozen_params"] != [n for n, p in named.items() if not p.requires_grad]):
            raise ValueError("optimizer names, shapes, dtype, tying, frozen set or group mapping mismatch")
        trainable = {n for n, p in named.items() if p.requires_grad}
        steps, unused = meta["param_steps"], meta["uninitialized_params"]
        if len(set(unused)) != len(unused) or set(steps) & set(unused) or set(steps) | set(unused) != trainable:
            raise ValueError("invalid initialized/uninitialized parameter partition")
        if set(meta["group_options"]) != set(layout):
            raise ValueError("optimizer group options mismatch")
        expected_keys, pending = set(), {}
        for group in optimizer.param_groups:
            options = meta["group_options"][group["name"]]
            # LR is the saved scheduler position; algorithm settings must stay compatible.
            for key in ("betas", "eps", "weight_decay", "amsgrad", "maximize", "capturable", "fused"):
                if _jsonable(group.get(key)) != options.get(key):
                    raise ValueError(f"optimizer option mismatch: {group['name']}/{key}")
            for name in layout[group["name"]]:
                p = named[name]
                if name in unused:
                    pending[p] = {}
                    continue
                step = steps[name]
                if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                    raise ValueError(f"invalid per-parameter step: {name}")
                fields = ["exp_avg", "exp_avg_sq"] + (["max_exp_avg_sq"] if options.get("amsgrad") else [])
                state = {}
                for field in fields:
                    key = f"{name}__{field}"
                    expected_keys.add(key)
                    tensor = state_tensors[key]
                    if tensor.shape != p.shape or tensor.dtype != torch.float32:
                        raise ValueError(f"invalid state tensor: {key}")
                    state[field] = tensor.detach().to(p.device).contiguous().clone()
                step_device = p.device if options.get("capturable") or options.get("fused") else "cpu"
                state["step"] = torch.tensor(step, dtype=torch.float32, device=step_device)
                if int(state["step"]) != step:
                    raise ValueError("AdamW step is not exactly representable in FP32")
                pending[p] = state
        if set(state_tensors) != expected_keys:
            raise ValueError("missing or unregistered optimizer tensor")
        optimizer.state.clear()
        optimizer.state.update(pending)
        for group in optimizer.param_groups:
            group.update(meta["group_options"][group["name"]])
            group["betas"] = tuple(group["betas"])
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointIntegrityError(f"invalid named optimizer state: {exc}") from exc


def _write_json(path, value):
    with Path(path).open("w") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _payload_identity(path):
    return {"size": path.stat().st_size, "sha256": file_sha256(path)}


_JSON_PAYLOADS = ("config", "numerics", "init_metadata", "param_group_map", "tokenizer_plain",
                  "optimizer_meta", "scheduler", "progress", "data_state", "update_plan", "rng_state", "recipe")
_REQUIRED = {f"{n}.json" for n in _JSON_PAYLOADS} | {"optimizer_state.safetensors", "checkpoint_meta.json"}


def save_training_checkpoint(checkpoints_root, model, optimizer, param_groups, *, step,
                             experiment_id, stage, tokenizer_plain_path, scheduler, progress,
                             data_state, update_plan, rng_state, recipe, init_metadata,
                             param_group_map=None, numerics=None, budgets=None, max_shard_bytes=None):
    """Call only at an update boundary. Serialization finishes before returning."""
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if max_shard_bytes is not None and max_shard_bytes < 1:
        raise ValueError("max_shard_bytes must be positive")
    root = Path(checkpoints_root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"step_{step:012d}"
    if destination.exists() and not quarantine_corrupt_checkpoint(destination):
        raise FileExistsError(destination)
    tensors, meta = extract_optimizer_state_by_name(model, optimizer, param_groups)
    audited_map = audit_param_groups(model, param_groups, stage)["param_group_map"]
    temp = Path(tempfile.mkdtemp(prefix=f".step_{step:012d}-", dir=root))
    try:
        if param_group_map is None:
            param_group_map = audited_map
        elif (param_group_map.get("parameter_to_group") != audited_map["parameter_to_group"]
              or set(param_group_map.get("frozen_parameters", [])) != set(meta["frozen_params"])):
            raise ValueError("param_group_map disagrees with the model/optimizer")
        docs = dict(config=model.config.to_dict(), numerics=numerics or build_numerics_spec(
                        model.config, attn_backend="auto", gdn_backend="auto"),
                    init_metadata=init_metadata, param_group_map=param_group_map, optimizer_meta=meta,
                    scheduler=scheduler, progress=progress, data_state=data_state, update_plan=update_plan,
                    rng_state=rng_state, recipe=recipe)
        for name, value in docs.items():
            _write_json(temp / f"{name}.json", value)
        shutil.copyfile(tokenizer_plain_path, temp / "tokenizer_plain.json")
        save_file(tensors, temp / "optimizer_state.safetensors")
        # Group only references here; copy a single shard at a time to bound CPU memory.
        shards, shard, size = [], {}, 0
        for name, tensor in sorted(model.state_dict().items()):
            if tensor.dtype != torch.float32:
                raise ValueError(f"FP32 model tensor required: {name}")
            nbytes = tensor.numel() * tensor.element_size()
            if shard and max_shard_bytes is not None and size + nbytes > max_shard_bytes:
                shards.append(shard)
                shard, size = {}, 0
            shard[name] = tensor
            size += nbytes
        if shard:
            shards.append(shard)
        weights = []
        for i, shard in enumerate(shards):
            name = "model.safetensors" if len(shards) == 1 else f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
            save_file({n: t.detach().cpu().contiguous().clone() for n, t in shard.items()}, temp / name)
            weights.append(name)
        identities = {}
        for path in temp.iterdir():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            identities[path.name] = _payload_identity(path)
        checkpoint_meta = dict(checkpoint_format_version="1.0", checkpoint_kind="training_checkpoint",
                               experiment_id=experiment_id, stage=stage, step=step, weights_files=weights,
                               payload_files_sha256={n: v["sha256"] for n, v in identities.items()})
        if budgets is not None:
            checkpoint_meta["budgets"] = budgets
        _write_json(temp / "checkpoint_meta.json", checkpoint_meta)
        identities["checkpoint_meta.json"] = _payload_identity(temp / "checkpoint_meta.json")
        for name, identity in identities.items():
            if _payload_identity(temp / name) != identity:
                raise CheckpointIntegrityError(f"payload changed while saving: {name}")
        manifest = dict(checkpoint_format_version="1.0", checkpoint_kind="training_checkpoint", step=step,
                        files_sha256={n: v["sha256"] for n, v in identities.items()},
                        files_size={n: v["size"] for n, v in identities.items()})
        _write_json(temp / "manifest.json.tmp", manifest)
        os.replace(temp / "manifest.json.tmp", temp / "manifest.json")
        _fsync_dir(temp)
        os.replace(temp, destination)
        _fsync_dir(root)
        return destination
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def quarantine_corrupt_checkpoint(path):
    """Keep invalid snapshots for diagnosis; never move a valid checkpoint."""
    path = Path(path)
    try:
        _verify_checkpoint(path)
    except CheckpointIntegrityError:
        destination = path.with_name(f"corrupt_{path.name}_{uuid.uuid4().hex}")
        os.replace(path, destination)
        _fsync_dir(path.parent)
        warnings.warn(f"isolated corrupt checkpoint: {path} -> {destination}", RuntimeWarning)
        return destination
    return None


def _verify_checkpoint(path):
    root = Path(path)
    try:
        manifest_path = root / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError("unsafe manifest")
        manifest = json.loads(manifest_path.read_text())
        if "bundle_format_version" in manifest:
            raise ValueError("model_bundle cannot be used for resume; training_checkpoint required")
        if "files_sha256" in manifest:
            hashes, sizes = manifest["files_sha256"], manifest["files_size"]
        else:
            entries = manifest["files"]
            hashes = {e["name"]: e["sha256"] for e in entries}
            sizes = {e["name"]: e["size"] for e in entries}
            if len(hashes) != len(entries):
                raise ValueError("duplicate manifest entries")
        if set(hashes) != set(sizes) or not _REQUIRED <= set(hashes):
            raise ValueError("manifest missing required payloads")
        for name, digest in hashes.items():
            payload = root / name
            if Path(name).name != name or name in {".", "..", "manifest.json"}:
                raise ValueError("checkpoint payloads require plain file names")
            if payload.is_symlink() or not payload.is_file():
                raise ValueError(f"missing/unsafe payload: {name}")
            if payload.stat().st_size != sizes[name] or file_sha256(payload) != digest:
                raise ValueError(f"payload size/SHA-256 mismatch: {name}")
        if {p.name for p in root.iterdir()} != set(hashes) | {"manifest.json"}:
            raise ValueError("unregistered checkpoint file/directory")
        meta = json.loads((root / "checkpoint_meta.json").read_text())
        if meta["checkpoint_kind"] != "training_checkpoint" or meta["checkpoint_format_version"] != "1.0":
            raise ValueError("unsupported training checkpoint kind/version")
        if type(meta["step"]) is not int or meta["step"] < 0 or meta["step"] != manifest["step"]:
            raise ValueError("checkpoint step mismatch")
        weights = meta["weights_files"]
        if (not weights or len(set(weights)) != len(weights)
                or any(not n.startswith("model") or not n.endswith(".safetensors") for n in weights)
                or set(hashes) != _REQUIRED | set(weights)):
            raise ValueError("invalid checkpoint weight list")
        if meta["payload_files_sha256"] != {n: h for n, h in hashes.items() if n != "checkpoint_meta.json"}:
            raise ValueError("checkpoint metadata disagrees with manifest")
        docs = {n: json.loads((root / f"{n}.json").read_text()) for n in _JSON_PAYLOADS}
        if any(not isinstance(value, dict) for value in docs.values()):
            raise ValueError("checkpoint JSON payloads must be objects")
        if meta["stage"] not in {"cold_start", "autonomous"}:
            raise ValueError("unknown checkpoint stage")
        frozen = {"vocab_reserved", "b_to_self"} if meta["stage"] == "cold_start" else {"vocab_reserved"}
        if set(docs["optimizer_meta"]["frozen_params"]) != frozen:
            raise ValueError("checkpoint frozen parameters disagree with stage")
        return dict(path=root, manifest=manifest, checkpoint_meta=meta, **docs)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CheckpointIntegrityError(f"invalid training checkpoint {root}: {exc}") from exc


def verify_resume_compatibility(checkpoint, *, experiment_id, stage, B_W, plan_sha256,
                                dataset_manifest_sha256, tokenizer_plain_sha256,
                                config=None, numerics=None, budgets=None, world_size=None):
    """World size is deliberately not a resume identity; all other values are exact."""
    data = _verify_checkpoint(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
    actual = dict(experiment_id=data["checkpoint_meta"]["experiment_id"], stage=data["checkpoint_meta"]["stage"],
                  B_W=data["recipe"].get("B_W", data["recipe"].get("target_batch_world_tokens")),
                  plan_sha256=data["update_plan"].get("plan_sha256"),
                  dataset_manifest_sha256=data["update_plan"].get("dataset_manifest_sha256"),
                  tokenizer_plain_sha256=data["checkpoint_meta"]["payload_files_sha256"]["tokenizer_plain.json"])
    expected = dict(experiment_id=experiment_id, stage=stage, B_W=B_W, plan_sha256=plan_sha256,
                    dataset_manifest_sha256=dataset_manifest_sha256, tokenizer_plain_sha256=tokenizer_plain_sha256)
    for key, value in expected.items():
        if value is None or actual[key] != value:
            raise CheckpointIntegrityError(f"resume {key} mismatch: {actual[key]!r} != {value!r}")
    for key, value in (("config", config), ("numerics", numerics)):
        if value is not None and data[key] != value:
            raise CheckpointIntegrityError(f"resume {key} mismatch")
    if budgets is not None and data["checkpoint_meta"].get("budgets") != budgets:
        raise CheckpointIntegrityError("resume K/B_W/M_max/S_win_max mismatch")


def load_training_checkpoint(path, *, model=None, optimizer=None, param_groups=None, expected=None):
    data = _verify_checkpoint(path)
    if expected is not None:
        verify_resume_compatibility(data, **expected)
    try:
        if optimizer is not None and model is None:
            raise ValueError("provide the model bound to optimizer, or rebuild optimizer after loading model")
        if model is None:
            model = QuestraModel(QuestraConfig.from_json(Path(path) / "config.json"))
            frozen = set(data["optimizer_meta"]["frozen_params"])
            for n, p in _checked_parameters(model):
                p.requires_grad_(n not in frozen)
        elif model.config.to_dict() != data["config"]:
            raise ValueError("model config differs from checkpoint")
        named = dict(sorted(_checked_parameters(model)))
        meta = data["optimizer_meta"]
        ids = {id(p): n for n, p in named.items()}
        if (meta["canonical_param_names"] != list(named)
                or meta["parameter_shapes"] != {n: list(p.shape) for n, p in named.items()}
                or meta["parameter_dtypes"] != {n: str(p.dtype) for n, p in named.items()}
                or meta["aliases"] != {n: ids[id(p)] for n, p in model.named_parameters(remove_duplicate=False)}
                or meta["frozen_params"] != [n for n, p in named.items() if not p.requires_grad]):
            raise ValueError("model parameters disagree with optimizer metadata")
        tensors = {}
        for filename in data["checkpoint_meta"]["weights_files"]:
            shard = load_file(Path(path) / filename)
            if set(tensors) & set(shard) or any(t.dtype != torch.float32 for t in shard.values()):
                raise ValueError("duplicate or non-FP32 model weight")
            tensors.update(shard)
        current = model.state_dict()
        if set(tensors) != set(current) or any(t.shape != current[n].shape for n, t in tensors.items()):
            raise ValueError("model weight names or shapes disagree with config")
        state_tensors = load_file(Path(path) / "optimizer_state.safetensors")
        if optimizer is not None:
            load_optimizer_state_by_name(model, optimizer, param_groups or optimizer.param_groups,
                                         state_tensors, data["optimizer_meta"])
        model.load_state_dict(tensors, strict=True)  # copy into the existing Parameter objects
        data.update(model=model, state_tensors=state_tensors)
        return data
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise CheckpointIntegrityError(f"cannot restore checkpoint: {exc}") from exc


def find_latest_valid_checkpoint(checkpoints_root):
    root = Path(checkpoints_root)
    for path in sorted(root.glob("step_*"), reverse=True):
        if not path.is_dir() or path.is_symlink():
            continue
        try:
            _verify_checkpoint(path)
            return path
        except CheckpointIntegrityError as exc:
            warnings.warn(str(exc), RuntimeWarning, stacklevel=2)
    return None


class LocalCheckpointRetention:
    def __init__(self, root_dir, keep_last_n=3, *, kind="checkpoints"):
        if not isinstance(keep_last_n, int) or keep_last_n < 1:
            raise ValueError("keep_last_n must be positive")
        self.root_dir = Path(root_dir).resolve()
        self.keep_last_n = keep_last_n
        self.receipts = self.root_dir / f".{kind}-uploads"
        self.pinned_paths = set()
        self._lock = threading.RLock()

    def pin(self, path):
        path = Path(path).resolve()
        if path.parent != self.root_dir:
            raise ValueError("pinned checkpoint must belong to retention root")
        with self._lock:
            self.pinned_paths.add(path)

    def unpin(self, path):
        with self._lock:
            self.pinned_paths.discard(Path(path).resolve())

    def read_receipt(self, path, *, destination=None):
        path = Path(path).resolve()
        receipt = self.receipts / f"{path.name}.json"
        manifest = path / "manifest.json"
        if not receipt.is_file() or not manifest.is_file():
            return None
        try:
            record = json.loads(receipt.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict) or record.get("manifest_sha256") != file_sha256(manifest):
            return None
        if destination is not None and record.get("destination") != destination:
            return None
        return record

    def has_receipt(self, path, *, destination=None):
        return self.read_receipt(path, destination=destination) is not None

    def prune(self):
        """Only successful readbacks earn receipts. A fresh process honors the same set."""
        if not self.receipts.exists():
            return []
        with self._lock, (self.receipts / ".lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            confirmed = []
            for receipt in self.receipts.glob("*.json"):
                path = self.root_dir / receipt.stem
                if (path in self.pinned_paths or path.is_symlink() or path.name in ("", ".", "..")
                        or not (path / "manifest.json").is_file()):
                    continue
                record = json.loads(receipt.read_text())
                if file_sha256(path / "manifest.json") == record["manifest_sha256"]:
                    confirmed.append((record["order"], path, receipt))
            removed = []
            for _, path, receipt in sorted(confirmed, reverse=True)[self.keep_last_n:]:
                # An overlapping attempt may still be reading this immutable snapshot.
                with (path / "manifest.json").open("rb") as manifest:
                    try:
                        fcntl.flock(manifest, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if receipt.exists():
                        shutil.rmtree(path)
                        receipt.unlink()
                        removed.append(path)
            if removed:
                _fsync_dir(self.root_dir)
                _fsync_dir(self.receipts)
            return removed
