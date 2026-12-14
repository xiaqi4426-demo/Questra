"""Replicated FP32 training: SUM first, clip once, preserve globally unused grads."""
from dataclasses import dataclass
import hashlib
import json
import math

import torch
import torch.distributed as dist

from .param_groups import _checked_parameters


class DistributedStepAbortError(RuntimeError):
    pass


class NonFiniteGradientError(DistributedStepAbortError):
    pass


def raise_if_rank_failed(error, *, device, process_group=None, phase, nonfinite=False):
    """Every rank calls once, before committing or entering the next phase."""
    code = (3 if nonfinite else
            2 if isinstance(error, torch.cuda.OutOfMemoryError) else
            int(error is not None))
    failed = torch.tensor(code, dtype=torch.int32, device=device)
    if dist.is_initialized():
        dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=process_group)
    if failed.item() == 3:
        raise NonFiniteGradientError(f"non-finite gradient during {phase}: {error or 'another rank'}") from error
    if failed.item() == 2:
        if error is not None:
            error.c05_measurement_oom = True
            raise error
        oom = DistributedStepAbortError(f"another rank hit CUDA OOM during {phase}")
        oom.c05_measurement_oom = True
        raise oom
    if failed.item():
        if error is not None:
            raise error
        raise DistributedStepAbortError(f"another rank failed during {phase}")


@dataclass(frozen=True)
class GradSyncResult:
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    global_used_count: int
    total_trainable_count: int
    used_param_names: tuple[str, ...]
    bucket_count: int


def zero_grad(optimizer):
    optimizer.zero_grad(set_to_none=True)


class ExplicitGradSynchronizer:
    def __init__(self, model, *, process_group=None, bucket_cap_bytes=64 * 1024 * 1024):
        if not isinstance(bucket_cap_bytes, int) or bucket_cap_bytes < 4:
            raise ValueError("bucket_cap_bytes must hold at least one FP32 element")
        self.named_parameters = sorted((n, p) for n, p in _checked_parameters(model) if p.requires_grad)
        self.trainable_params = [p for _, p in self.named_parameters]
        devices = {p.device for p in self.trainable_params}
        if len(devices) > 1 or any(p.dtype != torch.float32 for p in self.trainable_params):
            raise ValueError("synchronization requires FP32 master parameters on one device")
        self.device = next(iter(devices), torch.device("cpu"))
        self.process_group = process_group
        self.bucket_cap_bytes = bucket_cap_bytes

    def _reduce(self, tensor, op):
        if dist.is_initialized():
            dist.all_reduce(tensor, op=op, group=self.process_group)
        elif self.process_group is not None:
            raise RuntimeError("process_group supplied without initialized torch.distributed")

    @torch.no_grad()
    def sync_and_clip_gradients(self, *, max_grad_norm=1.0, local_error=None, local_oom=False):
        if not math.isfinite(max_grad_norm) or max_grad_norm < 0:
            local_error = "max_grad_norm must be finite and nonnegative"
        for name, p in self.named_parameters:
            if p.grad is not None and p.grad.layout != torch.strided:
                local_error = f"dense gradients required: {name}"
        code = 2 if local_oom else int(local_error is not None)
        failed = torch.tensor([code], dtype=torch.int32, device=self.device)
        self._reduce(failed, dist.ReduceOp.MAX)
        if failed.item():
            err = DistributedStepAbortError(
                local_error or "another rank failed before gradient synchronization")
            if failed.item() == 2:
                err.c05_measurement_oom = True
            raise err
        prep_failed = torch.zeros(1, dtype=torch.int32, device=self.device)
        mask = torch.tensor([p.grad is not None for p in self.trainable_params], dtype=torch.int32, device=self.device)
        if mask.numel():
            self._reduce(mask, dist.ReduceOp.MAX)
        used, newly_allocated = [], []
        prep_error = None
        try:
            for (name, p), active in zip(self.named_parameters, mask.tolist()):
                if not active:
                    p.grad = None
                    continue
                if p.grad is None:
                    newly_allocated.append(p)
                    p.grad = torch.zeros_like(p, memory_format=torch.contiguous_format)
                else:
                    p.grad = p.grad.contiguous()
                used.append((name, p))
            # The slices depend only on globally agreed usage and parameter shapes.
            capacity = min(self.bucket_cap_bytes // 4, sum(p.numel() for _, p in used))
            bucket = torch.empty(capacity, dtype=torch.float32, device=self.device)
        except Exception as exc:
            for p in newly_allocated:
                p.grad = None
            used.clear()
            prep_error = exc
            prep_failed.fill_(2 if isinstance(exc, torch.cuda.OutOfMemoryError) else 1)
        self._reduce(prep_failed, dist.ReduceOp.MAX)
        if prep_failed.item():
            if prep_error is not None:
                err = DistributedStepAbortError(
                    f"gradient buffer preparation failed: {type(prep_error).__name__}: {prep_error}")
                if prep_failed.item() == 2:
                    err.c05_measurement_oom = True
                raise err from prep_error
            for p in newly_allocated:
                p.grad = None
            err = DistributedStepAbortError("another rank failed while preparing gradient buffers")
            if prep_failed.item() == 2:
                err.c05_measurement_oom = True
            raise err
        slices, filled, count = [], 0, 0

        def flush():
            nonlocal filled, count
            if not filled:
                return
            self._reduce(bucket[:filled], dist.ReduceOp.SUM)
            for grad, start, length, offset in slices:
                grad[start:start + length].copy_(bucket[offset:offset + length])
            count += 1
            filled = 0
            slices.clear()

        for _, p in used:
            flat = p.grad.view(-1)
            start = 0
            while start < flat.numel():
                length = min(capacity - filled, flat.numel() - start)
                bucket[filled:filled + length].copy_(flat[start:start + length])
                slices.append((flat, start, length, filled))
                filled += length
                start += length
                if filled == capacity:
                    flush()
        flush()
        error, nonfinite = None, False
        try:
            norm = torch.nn.utils.clip_grad_norm_(self.trainable_params, max_grad_norm, error_if_nonfinite=True)
            after = (torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad) for _, p in used]))
                     if used else torch.tensor(0.0))
            if not math.isfinite(float(norm)) or not math.isfinite(float(after)):
                raise NonFiniteGradientError("non-finite gradient norm")
        except Exception as exc:
            error = exc
            nonfinite = isinstance(exc, NonFiniteGradientError) or "non-finite" in str(exc)
        raise_if_rank_failed(error, device=self.device, process_group=self.process_group,
                             phase="gradient clipping", nonfinite=nonfinite)
        return GradSyncResult(float(norm), float(after), len(used), len(self.trainable_params),
                              tuple(n for n, _ in used), count)


def verify_cross_rank_parity(model, optimizer, *, plan_sha256: str, next_step: int,
                             stage: str, backend="auto", numerics=None, process_group=None,
                             scheduler_state: dict | None = None, training_controls: dict | None = None):
    """All ranks enter this at startup/resume and fail together on any disagreement."""
    try:
        named = sorted(_checked_parameters(model))
        digest = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        names = {id(p): n for n, p in named}
        if any(id(p) not in names for p in optimizer.state):
            raise ValueError("foreign optimizer state")
        moments = {}
        for name, p in named:
            state = optimizer.state.get(p, {})
            moments[name] = {}
            for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if field in state:
                    tensor = state[field].detach().cpu().contiguous()
                    moments[name][field] = dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                        sha256=hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
        groups = [{**{k: v for k, v in g.items() if k not in {"params", "param_names"}},
                   "param_names": [names[id(p)] for p in g["params"]]} for g in optimizer.param_groups]
        payload = dict(moments=moments, groups=groups, backend=backend, numerics=numerics,
                       scheduler_state=scheduler_state, training_controls=training_controls,
                       config=model.config.to_dict() if hasattr(model, "config") else None,
                       model_sha256=digest.hexdigest(), parameters=[n for n, _ in named],
                       frozen=[n for n, p in named if not p.requires_grad],
                       aliases=sorted((n, names[id(p)]) for n, p in model.named_parameters(remove_duplicate=False)),
                       steps={n: (int(optimizer.state[p]["step"]) if optimizer.state.get(p) else None)
                              for n, p in named}, plan_sha256=plan_sha256, next_step=next_step, stage=stage)
        # Normalize tuples and scalar tensors, rejecting nonfinite configuration on every rank.
        payload = json.loads(json.dumps(payload, default=lambda v: v.item(), allow_nan=False))
    except Exception as exc:
        payload = {"error": str(exc)}
    gathered = [payload]
    if dist.is_initialized():
        gathered = [None] * dist.get_world_size(process_group)
        dist.all_gather_object(gathered, payload, group=process_group)
    elif process_group is not None:
        raise RuntimeError("process_group supplied without initialized torch.distributed")
    if any("error" in p for p in gathered) or any(p != gathered[0] for p in gathered[1:]):
        raise DistributedStepAbortError("cross-rank model/optimizer/plan/progress parity check failed")
    return payload
