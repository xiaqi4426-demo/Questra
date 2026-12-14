"""Replicated offline training with one immutable, rank-independent update plan."""
from contextlib import contextmanager
from dataclasses import replace
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import shutil
import sys
import threading
import time

import torch
import torch.distributed as dist

from questra_core.bundle import load_model_bundle
from questra_core.config import QuestraConfig, build_numerics_spec
from questra_core.init_route_a import file_sha256
from questra_core.model import QuestraModel
from .checkpointing import (CheckpointIntegrityError, LocalCheckpointRetention, _verify_checkpoint,
    find_latest_valid_checkpoint, load_training_checkpoint, save_training_checkpoint, quarantine_corrupt_checkpoint)
from .dataset import DatasetReader
from .distributed import (ExplicitGradSynchronizer, verify_cross_rank_parity, zero_grad,
    DistributedStepAbortError, NonFiniteGradientError, raise_if_rank_failed)
from .loss_and_metrics import StepMetricsAccumulator, compute_cold_start_window_loss
from .param_groups import build_optimizer_param_groups, audit_param_groups
from .plan import StepPlan, UpdatePlan, build_update_plan, assign_step_windows_lpt
from .platform_adapter import PlatformAdapter, _atomic_json
from .recipe import TrainingRecipe, make_autonomous_recipe
from .scheduler import WSDScheduler


def configure_training_optimizer(model, recipe):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name != 'vocab_reserved' and (name != 'b_to_self' or recipe.stage == 'autonomous'))
    model.set_gradient_checkpointing(recipe.gradient_checkpointing)
    model.train()
    groups = build_optimizer_param_groups(model, recipe.stage, backbone_lr_override=recipe.backbone_lr_override,
                                          group_overrides=recipe.group_overrides)
    return groups, torch.optim.AdamW(groups, betas=recipe.betas, eps=recipe.eps)


def create_update_plan(reader, recipe, *, metas=None):
    split = 'train_cold_start' if recipe.stage == 'cold_start' else 'train_autonomous'
    if metas is None:
        metas = reader.build_window_metas(split, K=recipe.num_candidates_k)
    return build_update_plan(metas, stage=recipe.stage, split=split,
        plan_seed=recipe.plan_seed, dataset_manifest_sha256=reader.dataset_manifest_sha256,
        target_batch_world_tokens=recipe.target_batch_world_tokens,
        core_letter_exposures=(reader.manifest.get("core_letter_audit", {}).get("window_ids")
                               if split == "train_autonomous" else None))


class TrainingInterrupted(RuntimeError):
    def __init__(self, signum):
        self.signum = signum
        self.exit_code = 128 + signum
        super().__init__(f'training stopped at a checkpoint boundary by signal {signum}')


def _configure_pcie_nccl_env(env=None):
    """Avoid PCIe P2P BAR / cuMem collective hangs on non-NVLink KVM hosts (e.g. rented A40 VMs)."""
    target = os.environ if env is None else env
    if 'NCCL_P2P_DISABLE' in target:
        return
    try:
        nvlink = subprocess.run(['nvidia-smi', 'nvlink', '-s'], capture_output=True,
                                text=True, timeout=5, check=False).stdout
    except OSError:
        nvlink = ''
    if 'Link ' not in nvlink:
        target.setdefault('NCCL_P2P_DISABLE', '1')
        target.setdefault('NCCL_IB_DISABLE', '1')
        target.setdefault('NCCL_CUMEM_ENABLE', '0')


class Trainer:
    """All ranks call run(); only rank zero writes or contacts the platform.

    An externally initialized group remains owned by its caller. step() exposes
    the same real update used by run(), retaining gradients for inspection.
    """
    def __init__(self, recipe, dataset_dir, *, experiment_id=None, c01_lock_path=None,
                 remote_mirror_dir=None, platform=None, process_group=None, device=None,
                 backend='auto', distributed_backend=None, validate=True, on_snapshot=None):
        self.recipe = recipe if isinstance(recipe, TrainingRecipe) else TrainingRecipe.from_dict(recipe)
        self.process_group = process_group
        self._owns_group = False
        if device is None:
            device = (f'cuda:{os.environ.get("LOCAL_RANK", "0")}' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
        if not dist.is_initialized() and 'RANK' in os.environ:
            backend_name = distributed_backend or ('nccl' if self.device.type == 'cuda' else 'gloo')
            timeout = datetime.timedelta(seconds=int(os.environ.get('QUESTRA_DIST_TIMEOUT_SECONDS', '3600')))
            if backend_name == 'nccl' and self.device.type == 'cuda':
                _configure_pcie_nccl_env()
                dist.init_process_group(backend_name, timeout=timeout, device_id=self.device)
            else:
                dist.init_process_group(backend_name, timeout=timeout)
            self._owns_group = True
        if process_group is not None and not dist.is_initialized():
            raise ValueError('process_group requires initialized torch.distributed')
        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank(process_group) if self.distributed else 0
        self.world_size = dist.get_world_size(process_group) if self.distributed else 1
        self.writer_rank = dist.get_global_rank(process_group, 0) if process_group is not None else 0
        self.backend = backend
        self.experiment_id = experiment_id or os.environ.get('QUESTRA_EXPERIMENT_ID', 'offline')
        self.platform = platform
        self._owns_platform = platform is None
        self._signal = 0
        self.completed_steps = 0
        self.skipped_zero_target_steps = 0
        self.last_metrics = None
        self.last_grad_sync = None
        self.last_checkpoint = None
        self.on_snapshot = on_snapshot
        self.last_rollout = None
        self.last_weight_version = None
        self._rows = None
        self._submitted_steps = set()
        self._exported_steps = set()
        self.snapshot_steps = set()
        self._download_root = None
        try:
            # Catch per-rank loading failures before any later collective.
            self._all_ranks(lambda: self._mount(dataset_dir, c01_lock_path, validate))
            if self.platform is None:
                self._writer(lambda: self._make_platform(remote_mirror_dir))
            decision = self._writer(self._choose_start)
            self._all_ranks(lambda: self._initialize(decision))
            verify_cross_rank_parity(self.model, self.optimizer, plan_sha256=self.plan.plan_sha256,
                next_step=self.completed_steps, stage=self.recipe.stage, backend=self.backend,
                numerics=self.numerics, process_group=self.process_group,
                scheduler_state=self.scheduler.state_dict(),
                training_controls=dict(experiment_id=self.experiment_id, recipe_kind=self.recipe.recipe_kind,
                    target_batch_world_tokens=self.recipe.target_batch_world_tokens,
                    max_grad_norm=self.recipe.max_grad_norm,
                    gradient_checkpointing=self.recipe.gradient_checkpointing, stop_step=self.stop_step,
                    max_steps=self.recipe.max_steps, checkpoint_every_steps=self.recipe.checkpoint_every_steps,
                    checkpoint_every_world_tokens=self.recipe.checkpoint_every_world_tokens,
                    lambda_act=self.recipe.lambda_act, num_candidates_k=self.recipe.num_candidates_k,
                    run_seed=self.recipe.run_seed, plan_seed=self.recipe.plan_seed,
                    bucket_cap_bytes=self.synchronizer.bucket_cap_bytes))
        except BaseException:
            self.close(suppress_errors=True)
            raise

    def _mount(self, dataset_dir, c01_lock_path, validate):
        # The contract validator scans the entire shared package once, before training.
        self.reader = DatasetReader(dataset_dir, c01_lock_path=c01_lock_path, validate=validate and self.rank == 0)
        self.split = 'train_cold_start' if self.recipe.stage == 'cold_start' else 'train_autonomous'
        metas = self.reader.build_window_metas(self.split, K=self.recipe.num_candidates_k)
        self.meta_map = {m.window_id: m for m in metas}
        self.budgets = dict(K=self.recipe.num_candidates_k, B_W=self.recipe.target_batch_world_tokens,
                            M_max=self.reader.m_max, S_win_max=self.reader.s_win_max)

    def _make_platform(self, remote_mirror_dir):
        self.platform = PlatformAdapter(Path(self.recipe.output_result_path).parent,
            retention=LocalCheckpointRetention(self.recipe.checkpoints_dir, self.recipe.keep_local_checkpoints),
            remote_mirror_dir=remote_mirror_dir)

    def _writer(self, function):
        result, error, original_exc = None, None, None
        if self.rank == 0:
            try:
                result = function()
            except Exception as exc:
                if not self.distributed:
                    raise
                original_exc = exc
                error = f'{type(exc).__name__}: {exc}'
        if self.distributed:
            payload = [result, error]
            dist.broadcast_object_list(payload, src=self.writer_rank, group=self.process_group)
            result, error = payload
        if error is not None:
            if original_exc is not None:
                raise original_exc
            raise DistributedStepAbortError(f'rank zero operation failed: {error}')
        return result

    def _all_ranks(self, function):
        error = None
        try:
            function()
        except Exception as exc:
            if not self.distributed:
                raise
            error = f'rank {self.rank}: {type(exc).__name__}: {exc}'
        if self.distributed:
            errors = [None] * self.world_size
            dist.all_gather_object(errors, error, group=self.process_group)
            if any(errors):
                raise RuntimeError('; '.join(e for e in errors if e))

    def _choose_start(self):
        recipe = self.recipe
        checkpoint = None
        if recipe.init_mode != 'initialize_from':
            local = find_latest_valid_checkpoint(recipe.checkpoints_dir)
            # SDK download paths must survive until every rank has loaded them.
            if self.platform.component is not None:
                self._download_root = Path(tempfile.mkdtemp(prefix='questra-resume-'))
            download = self._download_root / 'checkpoint' if self._download_root is not None else None
            remote = self.platform.latest_checkpoint(download)
            candidates = [Path(p) for p in (local, remote) if p is not None]
            if candidates:
                checkpoint = max(candidates, key=lambda p: _verify_checkpoint(p)['checkpoint_meta']['step'])
            if recipe.init_mode == 'resume' and checkpoint is None:
                raise CheckpointIntegrityError('resume requires a complete training_checkpoint')
        if checkpoint is not None:
            restored_step = _verify_checkpoint(checkpoint)['checkpoint_meta']['step']
            for path in Path(recipe.checkpoints_dir).glob('step_*'):
                if path.name[5:].isdigit() and int(path.name[5:]) > restored_step:
                    if not quarantine_corrupt_checkpoint(path):
                        raise CheckpointIntegrityError(f'valid checkpoint newer than selected resume: {path}')
            return {'mode': 'resume', 'path': str(checkpoint.resolve())}
        root = Path(recipe.checkpoints_dir)
        if root.exists() and any(root.iterdir()):
            raise ValueError('initialize_from requires an empty checkpoints_dir')
        if recipe.init_bundle_dir is None:
            raise ValueError('initialize_from requires init_bundle_dir')
        return {'mode': 'initialize_from', 'path': str(Path(recipe.init_bundle_dir).resolve())}

    def _initialize(self, decision):
        recipe = self.recipe
        self.start_mode = decision['mode']
        source = Path(decision['path'])
        ckpt = None
        if self.start_mode == 'resume':
            ckpt = _verify_checkpoint(source)
            self.plan = UpdatePlan.from_dict(ckpt['update_plan'])
            self.model = QuestraModel(QuestraConfig.from_dict(ckpt['config']))
            self.init_metadata = ckpt['init_metadata']
            self.base_metadata = self.init_metadata.get('training_base_model', {})
            # Run controls may change; training semantics and peak LRs may not.
            for key in ('stage', 'recipe_kind', 'target_batch_world_tokens', 'plan_seed', 'run_seed',
                        'betas', 'eps', 'max_grad_norm', 'backbone_lr_override', 'group_overrides',
                        'lambda_act', 'num_candidates_k'):
                if ckpt['recipe'].get(key) != recipe.to_dict()[key]:
                    raise CheckpointIntegrityError(f'resume recipe {key} mismatch')
        else:
            self.model, manifest = load_model_bundle(source)
            self.plan = create_update_plan(self.reader, recipe, metas=self.meta_map.values())
            self.base_metadata = manifest['base_model']
            self.init_metadata = json.loads((source / 'init_metadata.json').read_text())
            self.init_metadata = dict(self.init_metadata, training_base_model=self.base_metadata)
            if manifest['tokenizer_plain_sha256'] != file_sha256(self.reader.tokenizer_plain_path):
                raise ValueError('initial bundle tokenizer differs from dataset')
        self._validate_plan()
        self.numerics = build_numerics_spec(self.model.config, attn_backend=self.backend, gdn_backend=self.backend)
        self.model.to(self.device)
        self._configure_update(recipe.schedule_total_world_tokens or self.plan.total_world_tokens)
        if ckpt is not None:
            ckpt = load_training_checkpoint(source, model=self.model, optimizer=self.optimizer,
                param_groups=self.param_groups, expected=dict(experiment_id=self.experiment_id,
                    stage=recipe.stage, B_W=recipe.target_batch_world_tokens, plan_sha256=self.plan.plan_sha256,
                    budgets=self.budgets, numerics=self.numerics,
                    dataset_manifest_sha256=self.reader.dataset_manifest_sha256,
                    tokenizer_plain_sha256=file_sha256(self.reader.tokenizer_plain_path)))
            self.scheduler.load_state_dict(ckpt['scheduler'])
            self.completed_steps = ckpt['progress']['completed_steps']
            self.snapshot_steps = set(ckpt['progress'].get('snapshot_steps', ()))
            self.skipped_zero_target_steps = ckpt['progress'].get('skipped_zero_target_steps', 0)
            expected_cum = (self.plan.steps[self.completed_steps - 1].cum_world_tokens_after
                            if 0 < self.completed_steps <= self.plan.total_steps else 0)
            if (type(self.completed_steps) is not int or not 0 <= self.completed_steps <= self.plan.total_steps
                    or ckpt['checkpoint_meta']['step'] != self.completed_steps
                    or ckpt['data_state']['next_step'] != self.completed_steps
                    or self.scheduler.committed_steps != self.completed_steps
                    or self.scheduler.cum_world_tokens != expected_cum
                    or ckpt['progress']['cum_world_tokens'] != expected_cum
                    or ckpt['rng_state']['run_seed'] != recipe.run_seed
                    or ckpt['rng_state']['backend'] != self.backend):
                raise CheckpointIntegrityError('checkpoint progress, data cursor or token clock mismatch')
            self.last_checkpoint = source
        if recipe.stage == 'cold_start' and self.model.b_to_self.item() != 0.:
            raise ValueError('cold-start weights must have b_to_self frozen at zero')
        self.stop_step = min(self.plan.total_steps, recipe.max_steps or self.plan.total_steps)
        if self.completed_steps > self.stop_step:
            raise ValueError('max_steps is behind the restored completed_steps')

    @classmethod
    def for_windows(cls, model, rows, *, policy, steps, lambda_act=1., gradient_checkpointing=False,
                    schedule_total_world_tokens=None):
        """Train a supplied model on the same in-memory batch for each planned update."""
        from questra_sampling import unit_ids
        self = cls.__new__(cls)
        self._rows = tuple(rows)
        if not self._rows or steps < 1:
            raise ValueError('for_windows requires rows and a positive step count')
        self.policy, self.model, self.backend = policy, model, policy.backend
        self.device = model.device
        self.process_group = None
        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.writer_rank = 0
        self.completed_steps = self.skipped_zero_target_steps = 0
        self._owns_group = self._owns_platform = False
        self._download_root = self.platform = self.last_rollout = self.last_weight_version = None
        self.recipe = make_autonomous_recipe(init_mode='auto', lambda_act=lambda_act,
            num_candidates_k=policy.K, run_seed=policy.run_seed, gradient_checkpointing=gradient_checkpointing)
        raw = sum(len(unit_ids(u)) for row in self._rows for u in row['units'])
        count = raw - len(self._rows) + sum(row['is_doc_end'] for row in self._rows)
        ids = tuple(row['window_id'] for row in self._rows)
        self._steps = tuple(StepPlan(i + 1, ids, raw, count, count, len({
            row['document_id'] for row in self._rows}), count * (i + 1)) for i in range(steps))
        self._configure_update(max(1, schedule_total_world_tokens or (count * steps)))
        return self

    def _configure_update(self, total_world_tokens):
        recipe = self.recipe
        self.param_groups, self.optimizer = configure_training_optimizer(self.model, recipe)
        self.base_group_lrs = {g['name']: g['lr'] for g in self.param_groups}
        self.scheduler = WSDScheduler(recipe.stage, total_world_tokens, warmup_ratio=recipe.warmup_ratio,
            decay_ratio=recipe.decay_ratio, min_lr_ratio=recipe.min_lr_ratio)
        self.synchronizer = ExplicitGradSynchronizer(self.model, process_group=self.process_group)

    def _validate_plan(self):
        plan, recipe = self.plan, self.recipe
        if (plan.stage != recipe.stage or plan.split != self.split
                or plan.dataset_manifest_sha256 != self.reader.dataset_manifest_sha256
                or plan.target_batch_world_tokens != recipe.target_batch_world_tokens
                or plan.plan_seed != recipe.plan_seed
                or {wid for s in plan.steps for wid in s.window_ids} != self.meta_map.keys()):
            raise CheckpointIntegrityError('resume plan/stage/B_W/dataset membership mismatch')
        for step in plan.steps:
            rows = [self.meta_map[wid] for wid in step.window_ids]
            if (step.world_tokens != sum(m.n_world_tokens for m in rows)
                    or step.sup_tokens != sum(m.n_sup_tokens for m in rows)
                    or step.train_world_target_tokens != sum(m.train_world_target_tokens for m in rows)):
                raise CheckpointIntegrityError('plan token counts differ from compiled dataset')

    def step(self):
        """Execute the next planned update, or skip a global zero-target update."""
        steps = self.plan.steps if self._rows is None else self._steps
        step_plan = steps[self.completed_steps]
        zero_grad(self.optimizer)
        accumulator = StepMetricsAccumulator()
        local_error = None
        local_oom = False
        prefill = scoring = 0.
        decode_graph_replays = 0
        replay_start = time.perf_counter()
        try:
            if self._rows is None:
                windows = assign_step_windows_lpt(step_plan, self.meta_map, self.world_size)[self.rank]
            with torch.autocast(self.device.type, enabled=False), self.model.step_weight_cache():
                if self.recipe.stage == 'autonomous' and step_plan.train_world_target_tokens:
                    from questra_sampling import RolloutPolicy, rollout
                    from .autonomous import backward_reading_window_packed
                    if self._rows is None:
                        rows = self.reader.load_documents(self.split, windows)
                        policy = RolloutPolicy(weight_version=f'{self.experiment_id}/step-{self.completed_steps}',
                            K=self.recipe.num_candidates_k, M_max=self.reader.m_max,
                            S_win_max=self.reader.s_win_max, run_seed=self.recipe.run_seed,
                            step=self.completed_steps, backend=self.backend)
                    else:
                        rows = self._rows[self.rank::self.world_size]
                        version = self.policy.weight_version
                        if self.completed_steps:
                            version = f'{version}/step-{self.completed_steps}'
                        policy = replace(self.policy, weight_version=version,
                                         step=self.policy.step + self.completed_steps)
                    self.last_weight_version = policy.weight_version
                    self.last_rollout = rollout(self.model, rows, 'branched', policy)
                    decode_graph_replays = self.last_rollout.decode_graph_replays
                    prefill = self.last_rollout.prefill_generate_seconds
                    scoring = self.last_rollout.scoring_seconds
                    if self.device.type == 'cuda':
                        torch.cuda.synchronize(self.device)
                    replay_start = time.perf_counter()
                    for window in self.last_rollout.windows:
                        output = backward_reading_window_packed(self.model, window, window.scores,
                            denominator=step_plan.train_world_target_tokens, lambda_act=self.recipe.lambda_act,
                            backend=self.backend, gradient_checkpointing=self.recipe.gradient_checkpointing)
                        accumulator.add(output)
                elif self.recipe.stage == 'cold_start' and step_plan.sup_tokens:
                    for sequence in self.reader.load_cold_start(windows):
                        output = compute_cold_start_window_loss(self.model, sequence,
                            backend=self.backend, gradient_checkpointing=self.recipe.gradient_checkpointing)
                        accumulator.add(output)
                        if output.sup_target_count:
                            (output.total_loss_sum / step_plan.sup_tokens).backward()
                        del output
        except Exception as exc:
            if self._rows is not None and not self.distributed:
                raise
            local_oom = isinstance(exc, torch.cuda.OutOfMemoryError)
            local_error = f'{type(exc).__name__}: {exc}'
        # The synchronizer's error collective comes BEFORE metric collectives.
        nonfinite_gradient = False
        try:
            sync = self.synchronizer.sync_and_clip_gradients(
                max_grad_norm=self.recipe.max_grad_norm, local_error=local_error, local_oom=local_oom)
        except NonFiniteGradientError:
            # Every rank received the same failure flag; all still enter metrics/report.
            nonfinite_gradient = True
        metrics = accumulator.compute(distributed=self.distributed, process_group=self.process_group)
        if nonfinite_gradient:
            metrics['grad_norm_before_clip'] = float('nan')
        if any(not math.isfinite(value) for value in metrics.values()):
            if self._rows is None:
                self._writer(lambda: self.platform.log_step_metrics(self.completed_steps + 1, metrics))
            raise DistributedStepAbortError('platform did not reject nonfinite metrics')
        if metrics['world_target_count'] != step_plan.train_world_target_tokens:
            raise RuntimeError('global World target count differs from UpdatePlan')
        if metrics['sup_target_count'] != step_plan.sup_tokens:
            raise RuntimeError('global supervision denominator differs from UpdatePlan')
        update_error = None
        try:
            lrs = self.scheduler.apply_step_lr(self.optimizer, self.base_group_lrs,
                cum_after_step=self.scheduler.cum_world_tokens + step_plan.train_world_target_tokens)
            if step_plan.sup_tokens:
                self.optimizer.step()
        except Exception as exc:
            update_error = exc
        raise_if_rank_failed(update_error, device=self.device, process_group=self.process_group,
                             phase='optimizer update')
        if not step_plan.sup_tokens:
            self.skipped_zero_target_steps += 1
        self.scheduler.commit_tokens(step_plan.train_world_target_tokens)
        self.completed_steps += 1
        metrics.update(grad_norm_before_clip=sync.grad_norm_before_clip,
            grad_norm_after_clip=sync.grad_norm_after_clip, world_tokens=step_plan.train_world_target_tokens,
            raw_world_tokens=step_plan.world_tokens, unique_documents=step_plan.unique_documents,
            cum_world_tokens=self.scheduler.cum_world_tokens, skipped_zero_target_steps=self.skipped_zero_target_steps)
        metrics.update({f'lr.{name}': value for name, value in lrs.items()})
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        metrics.update(prefill_generate_seconds=prefill, scoring_seconds=scoring, decode_graph_replays=decode_graph_replays,
                       replay_backward_update_seconds=time.perf_counter() - replay_start)
        self.last_metrics, self.last_grad_sync = metrics, sync
        return metrics

    def request_stop(self, signum=signal.SIGTERM):
        self._signal = int(signum)

    def _stop_signal(self):
        stopped = torch.tensor(self._signal, dtype=torch.int32, device=self.device)
        if self.distributed:
            dist.all_reduce(stopped, op=dist.ReduceOp.MAX, group=self.process_group)
        return int(stopped)

    @contextmanager
    def _signals(self):
        previous = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous[signum] = signal.signal(signum, lambda sig, frame: self.request_stop(sig))
        try:
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def _export_bundle(self, step):
        # Cold-start promotion to #2.5 requires separate human approval.
        final = self.recipe.stage == 'autonomous' and step == self.plan.total_steps
        name = '#4' if final else f'step_{step:012d}'
        version = f'{self.experiment_id}/step-{step}'
        bundle_dir = Path(self.recipe.bundles_dir) / name
        if bundle_dir.exists():
            bundle_dir = bundle_dir.with_name(f'{name}-{self.platform.attempt_id}')
        self.platform.publish_model_bundle(bundle_dir, self.model,
            base_metadata=self.base_metadata, attn_backend=self.backend, gdn_backend=self.backend,
            init_metadata=dict(self.init_metadata, starting_point=name, weight_version=version, completed_steps=step,
                cum_world_tokens=self.scheduler.cum_world_tokens, plan_sha256=self.plan.plan_sha256),
            tokenizer_plain_path=self.reader.tokenizer_plain_path,
            param_group_map=audit_param_groups(self.model, self.param_groups, self.recipe.stage)['param_group_map'])
        self._exported_steps.add(step)
        return version if self.recipe.stage == 'autonomous' else None

    def _reconcile_pending_publications(self):
        """Re-submit unreceipted local checkpoints/bundles and missing milestone exports on resume."""
        if self.distributed:
            dist.barrier(group=self.process_group)

        def reconcile():
            checkpoints_root = Path(self.recipe.checkpoints_dir).resolve()
            if checkpoints_root.is_dir():
                for ckpt_dir in sorted(checkpoints_root.glob('step_*')):
                    if not ckpt_dir.is_dir() or ckpt_dir.is_symlink():
                        continue
                    try:
                        data = _verify_checkpoint(ckpt_dir)
                    except CheckpointIntegrityError:
                        continue
                    step = data['checkpoint_meta']['step']
                    if step > self.completed_steps or step in self._submitted_steps:
                        continue
                    receipt = self.platform.checkpoint_receipt(ckpt_dir)
                    if receipt is None:
                        self.platform.submit_checkpoint(ckpt_dir)
                    else:
                        self.platform.latest_local_complete_step = max(
                            step, self.platform.latest_local_complete_step or 0)
                        if self.platform.has_remote:
                            self.platform.latest_remote_complete_step = max(
                                step, self.platform.latest_remote_complete_step or 0)
                    self._submitted_steps.add(step)
            if (self.last_checkpoint is not None
                    and self.last_checkpoint.resolve().parent != checkpoints_root):
                self._submitted_steps.add(self.completed_steps)
                if self.platform.has_remote:
                    self.platform.latest_remote_complete_step = max(
                        self.completed_steps, self.platform.latest_remote_complete_step or 0)

            bundles_root = Path(self.recipe.bundles_dir).resolve()
            if bundles_root.is_dir():
                pending_bundles = {}
                for bundle_dir in sorted(bundles_root.iterdir()):
                    if (not bundle_dir.is_dir() or bundle_dir.is_symlink()
                            or bundle_dir.name.startswith('.')):
                        continue
                    meta_path = bundle_dir / 'init_metadata.json'
                    if not meta_path.is_file() or not (bundle_dir / 'manifest.json').is_file():
                        continue
                    try:
                        meta = json.loads(meta_path.read_text())
                    except (OSError, json.JSONDecodeError):
                        continue
                    if meta.get('plan_sha256') != self.plan.plan_sha256:
                        continue
                    step = meta.get('completed_steps')
                    if type(step) is not int or step > self.completed_steps:
                        continue
                    if meta.get('weight_version') != f'{self.experiment_id}/step-{step}':
                        continue
                    receipt = self.platform.bundle_receipt(bundle_dir)
                    if receipt is not None:
                        self._exported_steps.add(step)
                        resolved = str(bundle_dir.resolve())
                        if resolved not in self.platform.local_bundles:
                            self.platform.local_bundles.append(resolved)
                        if receipt.get('uri') and not any(e['uri'] == receipt['uri'] for e in self.platform.remote_bundles):
                            self.platform.remote_bundles.append(dict(local_path=resolved, uri=receipt['uri']))
                    else:
                        pending_bundles.setdefault(step, []).append(bundle_dir)
                for step, dirs in sorted(pending_bundles.items()):
                    if step in self._exported_steps:
                        continue
                    for bundle_dir in reversed(dirs):
                        try:
                            self.platform.publish_existing_model_bundle(bundle_dir, managed=True)
                        except ValueError:
                            if step == self.completed_steps:
                                continue
                            raise
                        self._exported_steps.add(step)
                        break

            exported_version = None
            if (self.completed_steps in self.snapshot_steps
                    and self.completed_steps not in self._exported_steps):
                version = f'{self.experiment_id}/step-{self.completed_steps}'
                remote_uri = self.platform.remote_bundle_published(version=version, plan_sha256=self.plan.plan_sha256)
                if remote_uri:
                    self._exported_steps.add(self.completed_steps)
                    if not any(e['uri'] == remote_uri for e in self.platform.remote_bundles):
                        self.platform.remote_bundles.append(dict(local_path=None, uri=remote_uri))
                else:
                    exported_version = self._export_bundle(self.completed_steps)
            return exported_version

        exported_version = self._writer(reconcile)
        if exported_version is not None:
            self._writer(lambda: self.on_snapshot(self.model, exported_version)
                         if self.on_snapshot is not None else None)
        if self.distributed:
            dist.barrier(group=self.process_group)

    def _save(self, *, export_bundle=False):
        if self.distributed:
            dist.barrier(group=self.process_group)
        def save():
            step = self.completed_steps
            if export_bundle:
                self.snapshot_steps.add(step)
            path = Path(self.recipe.checkpoints_dir).resolve() / f'step_{step:012d}'
            if not path.exists() or path != self.last_checkpoint:
                path = save_training_checkpoint(self.recipe.checkpoints_dir, self.model, self.optimizer,
                    self.param_groups, step=step, experiment_id=self.experiment_id, stage=self.recipe.stage,
                    tokenizer_plain_path=self.reader.tokenizer_plain_path, scheduler=self.scheduler.state_dict(),
                    progress=dict(completed_steps=step, cum_world_tokens=self.scheduler.cum_world_tokens,
                        skipped_zero_target_steps=self.skipped_zero_target_steps, snapshot_steps=sorted(self.snapshot_steps)),
                    data_state=dict(next_step=step), update_plan=self.plan.to_dict(),
                    rng_state=dict(run_seed=self.recipe.run_seed, backend=self.backend),
                    recipe=self.recipe.to_dict(), budgets=self.budgets,
                    init_metadata=self.init_metadata, numerics=self.numerics)
            self.last_checkpoint = path
            path = path.resolve()
            self.platform.latest_local_complete_step = max(step, self.platform.latest_local_complete_step or 0)
            if step not in self._submitted_steps:
                self.platform.submit_checkpoint(path)
                self._submitted_steps.add(step)
            exported_version = None
            if export_bundle and step not in self._exported_steps:
                exported_version = self._export_bundle(step)
            return str(path), exported_version
        path, exported_version = self._writer(save)
        self.last_checkpoint = Path(path)
        if export_bundle:
            self.snapshot_steps.add(self.completed_steps)
        if exported_version is not None:
            self._writer(lambda: self.on_snapshot(self.model, exported_version)
                         if self.on_snapshot is not None else None)
        if self.distributed:
            dist.barrier(group=self.process_group)

    def run(self):
        """Finish the configured target; signals save and raise a nonzero interruption."""
        with self._signals():
            if self.completed_steps < self.stop_step:
                def clear_previous_result():
                    for path in {Path(self.recipe.output_result_path), self.platform.root_dir / 'result.json'}:
                        path.unlink(missing_ok=True)
                self._writer(clear_previous_result)
            if self.start_mode == 'resume' and self.completed_steps > 0:
                self._reconcile_pending_publications()
            while self.completed_steps < self.stop_step:
                signum = self._stop_signal()
                if signum:
                    self._save()
                    self._writer(self.platform.wait_for_uploads if self.rank == 0 else lambda: None)
                    raise TrainingInterrupted(signum)
                prev_cum = self.scheduler.cum_world_tokens
                metrics = self.step()
                def report():
                    self.platform.log_step_metrics(self.completed_steps, metrics)
                    self.platform.report_progress(self.scheduler.cum_world_tokens,
                        total=self.plan.total_world_tokens, unit='world_tokens')
                self._writer(report)
                signum = self._stop_signal()
                period = self.recipe.checkpoint_every_world_tokens
                milestone = bool(period and prev_cum // period < self.scheduler.cum_world_tokens // period)
                periodic = bool(self.recipe.checkpoint_every_steps and
                                self.completed_steps % self.recipe.checkpoint_every_steps == 0)
                finished = self.completed_steps == self.stop_step
                saved = periodic or milestone or finished or signum
                if saved:
                    self._save(export_bundle=milestone or finished)
                signum = self._stop_signal()
                if signum:
                    if not saved:
                        self._save()
                    self._writer(self.platform.wait_for_uploads if self.rank == 0 else lambda: None)
                    raise TrainingInterrupted(signum)
            # A crash may have saved the last update but not exported its bundle.
            # Re-entering at the target must still publish all required artifacts.
            self._save(export_bundle=True)
            # A signal received during the final upload must still prevent success.
            self._writer(self.platform.wait_for_uploads if self.rank == 0 else lambda: None)
            signum = self._stop_signal()
            if signum:
                raise TrainingInterrupted(signum)
            # A resumed checkpoint can already have reached this explicit target.
            def finalize():
                result = self.platform.finalize(dict(experiment_id=self.experiment_id, status='complete',
                    stage=self.recipe.stage, stage_complete=self.completed_steps == self.plan.total_steps,
                    completed_steps=self.completed_steps, total_steps=self.plan.total_steps,
                    cum_world_tokens=self.scheduler.cum_world_tokens, plan_sha256=self.plan.plan_sha256,
                    skipped_zero_target_steps=self.skipped_zero_target_steps))
                destination = Path(self.recipe.output_result_path)
                if destination.resolve() != (self.platform.root_dir / 'result.json').resolve():
                    _atomic_json(destination, result)
                return result
            return self._writer(finalize)

    def close(self, *, suppress_errors=False):
        cleanup = []
        if self.rank == 0 and self.platform is not None and (self._owns_platform or suppress_errors):
            cleanup.append(lambda: self.platform.close(suppress_errors=suppress_errors))
        if self.rank == 0 and self._download_root is not None:
            cleanup.append(lambda: shutil.rmtree(self._download_root))
        if self._owns_group and dist.is_initialized():
            def synchronize_close():
                if self.distributed:
                    try:
                        dist.barrier(group=self.process_group)
                    except Exception as exc:
                        print(f'Questra cleanup synchronization failed: {exc!r}', file=sys.stderr)
            cleanup.extend([synchronize_close, dist.destroy_process_group])
        first_error = None
        for close in cleanup:
            try:
                close()
            except BaseException as exc:
                if suppress_errors or first_error is not None:
                    print(f'Questra trainer cleanup failed: {exc!r}', file=sys.stderr)
                else:
                    first_error = exc
        if self._owns_platform:
            self.platform = None
        self._download_root = None
        self._owns_group = False
        if first_error is not None:
            raise first_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close(suppress_errors=exc_val is not None)


def run_training(recipe, dataset_dir, **kwargs):
    with Trainer(recipe, dataset_dir, **kwargs) as trainer:
        return trainer.run()
