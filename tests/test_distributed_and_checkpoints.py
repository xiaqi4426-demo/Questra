"""Real Gloo collectives, named AdamW recovery, and interrupted publication."""
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import atexit
import copy
import json
from pathlib import Path
import shutil
import threading
import time
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from questra_core.bundle import save_model_bundle, model_state_sha256, load_model_bundle
from questra_core.init_route_a import file_sha256
from questra_training.distributed import (ExplicitGradSynchronizer, DistributedStepAbortError,
                                         verify_cross_rank_parity, zero_grad)
from questra_training.checkpointing import (extract_optimizer_state_by_name, load_optimizer_state_by_name,
    save_training_checkpoint, load_training_checkpoint, find_latest_valid_checkpoint,
    verify_resume_compatibility, LocalCheckpointRetention, CheckpointIntegrityError, _verify_checkpoint)
from questra_training.param_groups import bundle_param_group_map, build_optimizer_param_groups
from questra_training.platform_adapter import PlatformAdapter, NonFiniteMetricError, StaleUploadAttemptError
from test_model_and_init import make_model


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab_legacy = torch.nn.Parameter(torch.linspace(.2, 1.2, 769))
        self.single = torch.nn.Parameter(torch.tensor([.7, .3]))
        self.momentum = torch.nn.Parameter(torch.tensor([.6]))
        self.zero = torch.nn.Parameter(torch.tensor([.8]))
        self.cancel = torch.nn.Parameter(torch.tensor([.9]))
        self.b_to_self = torch.nn.Parameter(torch.tensor([0.0]), requires_grad=False)


def toy_optimizer(model):
    return torch.optim.AdamW([dict(name=n, params=[p], param_names=[n])
                              for n, p in model.named_parameters() if p.requires_grad], lr=.03, weight_decay=.2)


def compare_models_and_states(model, opt, reference, refopt):
    for (name, p), (_, q) in zip(model.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(p, q, rtol=2e-6, atol=2e-7, msg=name)
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, rtol=2e-6, atol=2e-7, msg=name)
        assert set(opt.state.get(p, {})) == set(refopt.state.get(q, {}))
        for key, value in opt.state.get(p, {}).items():
            torch.testing.assert_close(value, refopt.state[q][key], rtol=2e-6, atol=2e-7, msg=f'{name}/{key}')


def window_loss(model, index):
    result = [2, 9, 1][index] * model.vocab_legacy.square().sum() / 12
    if index == 0:
        result = result + model.single.square().sum() / 12
    return result + model.zero.sum() * 0 + model.cancel.sum() * [1000, -1000, 0][index]


def _gloo_worker(rank, world_size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank,
                            world_size=world_size, timeout=timedelta(seconds=40))
    try:
        model, reference = Toy(), Toy()
        opt, refopt = toy_optimizer(model), toy_optimizer(reference)
        for m, o in ((model, opt), (reference, refopt)):
            sum(p.sum() for p in m.parameters() if p.requires_grad).backward()
            o.step()
            zero_grad(o)
        old_unused = model.momentum.detach().clone()
        old_state = {k: v.clone() for k, v in opt.state[model.momentum].items()}
        for i in range(3):
            window_loss(reference, i).backward()
            if i % world_size == rank:
                window_loss(model, i).backward()
        before = torch.nn.utils.clip_grad_norm_(list(reference.parameters()), .7, error_if_nonfinite=True)
        sync = ExplicitGradSynchronizer(model, bucket_cap_bytes=1024)
        result = sync.sync_and_clip_gradients(max_grad_norm=.7)
        assert result.bucket_count == 4
        assert result.global_used_count == 4 and result.total_trainable_count == 5
        assert result.used_param_names == ('cancel', 'single', 'vocab_legacy', 'zero')
        assert result.grad_norm_before_clip == pytest.approx(float(before), rel=1e-6)
        assert result.grad_norm_after_clip <= .700001
        assert model.cancel.grad.item() == 0 and model.zero.grad.item() == 0
        opt.step()
        refopt.step()
        compare_models_and_states(model, opt, reference, refopt)
        assert torch.equal(model.momentum, old_unused)
        assert all(torch.equal(v, opt.state[model.momentum][k]) for k, v in old_state.items())
        assert int(opt.state[model.cancel]['step']) == 2 and not opt.state.get(model.b_to_self)
        verify_cross_rank_parity(model, opt, plan_sha256='plan', next_step=2, stage='cold_start')
        zero_grad(opt)
        zero_grad(refopt)
        (reference.momentum.sum() * 2).backward()
        if rank == 0:
            (model.momentum.sum() * 2).backward()
        sync.sync_and_clip_gradients(max_grad_norm=.7)
        torch.nn.utils.clip_grad_norm_(list(reference.parameters()), .7)
        opt.step()
        refopt.step()
        compare_models_and_states(model, opt, reference, refopt)
        assert model.vocab_legacy.grad is None and int(opt.state[model.vocab_legacy]['step']) == 2
        zero_grad(opt)
        local = [torch.tensor([1000., 0.]), torch.tensor([-999., 1.]), torch.tensor([0., 0.])]
        expected = torch.stack(local).sum(0)
        for i in range(3):
            if i % world_size == rank:
                (model.single * local[i]).sum().backward()
        sync.sync_and_clip_gradients(max_grad_norm=1)
        expected = expected / (expected.norm() + 1e-6)
        torch.testing.assert_close(model.single.grad, expected)
        locally_clipped = sum(x * min(1., 1 / (x.norm().item() + 1e-6)) for x in local)
        assert (expected - locally_clipped).norm() > .9
        with pytest.raises(DistributedStepAbortError):
            sync.sync_and_clip_gradients(local_error='injected backward failure' if rank == world_size - 1 else None)
        dist.barrier()
        if world_size > 1:
            with pytest.raises(DistributedStepAbortError):
                verify_cross_rank_parity(model, opt, plan_sha256='plan', next_step=rank, stage='cold_start')
            with torch.no_grad():
                model.single[0] += rank
            with pytest.raises(DistributedStepAbortError):
                verify_cross_rank_parity(model, opt, plan_sha256='plan', next_step=3, stage='cold_start')
        zero_grad(opt)
        if rank == 0:
            model.single.grad = torch.full_like(model.single, float('nan'))
        with pytest.raises(RuntimeError, match='non-finite'):
            sync.sync_and_clip_gradients()
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('world_size', [1, 2, 4])
def test_real_gloo_sum_buckets_unused_clip_abort_and_parity(tmp_path, world_size):
    mp.spawn(_gloo_worker, args=(world_size, str(tmp_path / 'rendezvous')), nprocs=world_size, join=True)


def _buffer_oom_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=5))
    try:
        model = Toy()
        sync = ExplicitGradSynchronizer(model, bucket_cap_bytes=1024)
        local, missing = ((model.vocab_legacy, model.single) if rank == 0
                          else (model.single, model.vocab_legacy))
        local.sum().backward()
        original_grad = local.grad
        error = torch.OutOfMemoryError('simulated OOM')

        def fail_bucket(*args, **kwargs):
            assert missing.grad is not None
            raise error

        with pytest.MonkeyPatch.context() as patch:
            if rank == 1:
                patch.setattr(torch, 'empty', fail_bucket)
            dist.barrier()
            started = time.monotonic()
            expected = 'simulated OOM' if rank == 1 else 'another rank failed while preparing gradient buffers'
            with pytest.raises(DistributedStepAbortError, match=expected) as caught:
                sync.sync_and_clip_gradients()
            assert caught.value.__cause__ is (error if rank == 1 else None)
        dist.barrier()
        assert time.monotonic() - started < 3
        assert missing.grad is None and local.grad is original_grad
    finally:
        dist.destroy_process_group()


def test_post_mask_bucket_oom_aborts_both_ranks(tmp_path):
    mp.spawn(_buffer_oom_worker, args=(str(tmp_path / 'buffer-oom-store'),), nprocs=2, join=True)


def test_local_fast_path_and_empty_gradients():
    model = Toy()
    opt = toy_optimizer(model)
    sync = ExplicitGradSynchronizer(model, bucket_cap_bytes=4)
    empty = sync.sync_and_clip_gradients()
    assert empty.global_used_count == empty.bucket_count == empty.grad_norm_after_clip == 0
    (model.single.sum() * 3).backward()
    assert sync.sync_and_clip_gradients(max_grad_norm=1).bucket_count == 2
    zero_grad(opt)
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(DistributedStepAbortError):
        sync.sync_and_clip_gradients(local_error='failure')


def checkpoint_fixture(tmp_path):
    model = make_model(num_hidden_layers=2)
    groups = build_optimizer_param_groups(model, 'cold_start')
    opt = torch.optim.AdamW(groups, betas=(.9, .98))
    for n in range(2):
        zero_grad(opt)
        model.vocab_legacy.sum().backward()
        if n == 0:
            model.b_to_world.sum().backward()
        opt.step()
    token = tmp_path / 'tokenizer.json'
    token.write_text('{"test_tokenizer":true}')
    kwargs = dict(experiment_id='exp', stage='cold_start', tokenizer_plain_path=token,
                  scheduler={'cum_world_tokens': 42}, progress={'next_step': 3, 'cum_world_tokens': 42},
                  data_state={'next_step': 3}, update_plan={'plan_sha256': 'plan', 'dataset_manifest_sha256': 'data'},
                  rng_state={'seed': 123}, recipe={'B_W': 16384, 'world_size': 2}, init_metadata={'route': 'A'})
    return model, groups, opt, kwargs


def save_fixture(root, fixture, step=2, **extra):
    model, groups, opt, kwargs = fixture
    return save_training_checkpoint(root, model, opt, groups, step=step, **kwargs, **extra)


def test_named_optimizer_reordered_groups_exact_resume_and_lazy_state(tmp_path):
    model, groups, opt, _ = checkpoint_fixture(tmp_path)
    opt.state[model.b_to_world]['step'] = 1  # Also accept older integer step serialization.
    tensors, meta = extract_optimizer_state_by_name(model, opt, groups)
    assert meta['param_steps']['vocab_legacy'] == 2 and meta['param_steps']['b_to_world'] == 1
    assert 'b_to_self' in meta['frozen_params'] and meta['uninitialized_params']
    target = copy.deepcopy(model)
    new_groups = build_optimizer_param_groups(target, 'cold_start')[::-1]
    for group in new_groups:
        group['params'].reverse()
        group['param_names'].reverse()
    new_opt = torch.optim.AdamW(new_groups, betas=(.9, .98))
    load_optimizer_state_by_name(target, new_opt, new_groups, tensors, meta)
    restored_tensors, restored_meta = extract_optimizer_state_by_name(target, new_opt, new_groups)
    assert meta == restored_meta
    assert all(torch.equal(t, restored_tensors[n]) for n, t in tensors.items())
    for name in meta['uninitialized_params']:
        assert new_opt.state[dict(target.named_parameters())[name]] == {}
    assert target.b_to_self not in new_opt.state
    opt.state[model.b_to_world]['step'] = torch.tensor(1.)
    for m, o in ((model, opt), (target, new_opt)):
        zero_grad(o)
        (m.vocab_legacy.sum() + m.b_to_world.sum() + m.vocab_switch.sum()).backward()
        o.step()
    assert model_state_sha256(model) == model_state_sha256(target)


@pytest.mark.parametrize('fault', ['shape', 'dtype', 'names', 'group', 'alias', 'frozen', 'extra_tensor'])
def test_optimizer_metadata_rejects_mismatch(tmp_path, fault):
    model, groups, opt, _ = checkpoint_fixture(tmp_path)
    tensors, meta = extract_optimizer_state_by_name(model, opt, groups)
    key = next(iter(tensors))
    if fault == 'shape':
        tensors[key] = tensors[key].reshape(-1)[:1]
    elif fault == 'dtype':
        tensors[key] = tensors[key].bfloat16()
    elif fault == 'names':
        meta['uninitialized_params'].append('missing_parameter')
    elif fault == 'group':
        meta['groups']['vocab_legacy'] = ['b_to_world']
    elif fault == 'alias':
        meta['aliases']['lm_head.weight'] = 'vocab_legacy'
    elif fault == 'frozen':
        meta['frozen_params'].remove('b_to_self')
    else:
        tensors['extra'] = torch.zeros(1)
    with pytest.raises(CheckpointIntegrityError):
        load_optimizer_state_by_name(model, opt, groups, tensors, meta)


@pytest.mark.parametrize('shard_bytes', [None, 4096])
def test_flat_checkpoint_roundtrip_local_and_sdk_manifest(tmp_path, shard_bytes):
    fixture = checkpoint_fixture(tmp_path)
    root = save_fixture(tmp_path / 'checkpoints', fixture, max_shard_bytes=shard_bytes)
    assert all(p.is_file() for p in root.iterdir())
    loaded = load_training_checkpoint(root)
    assert model_state_sha256(loaded['model']) == model_state_sha256(fixture[0])
    assert not loaded['model'].b_to_self.requires_grad
    assert (len(loaded['checkpoint_meta']['weights_files']) > 1) if shard_bytes else (len(loaded['checkpoint_meta']['weights_files']) == 1)
    expected = dict(experiment_id='exp', stage='cold_start', B_W=16384, plan_sha256='plan',
                    dataset_manifest_sha256='data', tokenizer_plain_sha256=file_sha256(fixture[3]['tokenizer_plain_path']))
    verify_resume_compatibility(loaded, **expected, world_size=4)
    for key in expected:
        wrong = dict(expected)
        wrong[key] = 'wrong'
        with pytest.raises(CheckpointIntegrityError, match=key):
            verify_resume_compatibility(loaded, **wrong)
    manifest = loaded['manifest']
    sdk = dict(step=2, files=[dict(name=n, sha256=h, size=manifest['files_size'][n])
                             for n, h in manifest['files_sha256'].items()])
    (root / 'manifest.json').write_text(json.dumps(sdk))
    assert model_state_sha256(load_training_checkpoint(root)['model']) == model_state_sha256(fixture[0])


@pytest.mark.parametrize('fault', ['missing_manifest', 'missing_payload', 'same_size_byte', 'self_hash'])
def test_corrupt_explicit_resume_rejected_auto_falls_back(tmp_path, fault):
    fixture = checkpoint_fixture(tmp_path)
    root = tmp_path / 'checkpoints'
    older = save_fixture(root, fixture, step=1)
    bad = save_fixture(root, fixture, step=2)
    if fault == 'missing_manifest':
        (bad / 'manifest.json').unlink()
    elif fault == 'missing_payload':
        (bad / 'scheduler.json').unlink()
    elif fault == 'same_size_byte':
        path = bad / 'optimizer_state.safetensors'
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(data)
    else:
        path = bad / 'manifest.json'
        manifest = json.loads(path.read_text())
        manifest['files_sha256']['manifest.json'] = 'self'
        manifest['files_size']['manifest.json'] = path.stat().st_size
        path.write_text(json.dumps(manifest))
    with pytest.raises(CheckpointIntegrityError):
        load_training_checkpoint(bad)
    with pytest.warns(RuntimeWarning):
        assert find_latest_valid_checkpoint(root) == older


def test_bundle_cannot_resume_and_failed_save_not_visible(tmp_path, monkeypatch):
    fixture = checkpoint_fixture(tmp_path)
    model, _, _, kwargs = fixture
    bundle = tmp_path / 'bundle'
    save_model_bundle(bundle, model,
        param_group_map=bundle_param_group_map(model),
        tokenizer_plain_path=kwargs['tokenizer_plain_path'], base_metadata={}, init_metadata={})
    with pytest.raises(CheckpointIntegrityError, match='model_bundle'):
        load_training_checkpoint(bundle)
    import questra_training.checkpointing as module
    real_write = module._write_json
    def interrupt(path, value):
        if Path(path).name == 'manifest.json.tmp':
            raise OSError('injected power loss before manifest')
        real_write(path, value)
    monkeypatch.setattr(module, '_write_json', interrupt)
    with pytest.raises(OSError, match='power loss'):
        save_fixture(tmp_path / 'checkpoints', fixture)
    assert find_latest_valid_checkpoint(tmp_path / 'checkpoints') is None
    assert list((tmp_path / 'checkpoints').iterdir()) == []


def test_pinned_retention_and_bounded_upload_backpressure(tmp_path, monkeypatch):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    fixture = checkpoint_fixture(tmp_path)
    root, remote = tmp_path / 'checkpoints', tmp_path / 'remote'
    retention = LocalCheckpointRetention(root, keep_last_n=1)
    entered, release = threading.Event(), threading.Event()
    def block(event, source, destination):
        if event == 'before_manifest' and source.name.endswith('001'):
            entered.set()
            assert release.wait(20)
    adapter = PlatformAdapter(tmp_path / 'run', retention=retention, remote_mirror_dir=remote, upload_hook=block)
    first = save_fixture(root, fixture, step=1)
    adapter.submit_checkpoint(first)
    assert entered.wait(10)
    assert adapter.latest_remote_complete_step is None and adapter.latest_checkpoint() is None
    assert not list(remote.glob('checkpoints/**/manifest.json'))
    second = save_fixture(root, fixture, step=2)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(adapter.submit_checkpoint, second)
    try:
        for _ in range(1000):
            if second.resolve() in retention.pinned_paths:
                break
            threading.Event().wait(.005)
        assert second.resolve() in retention.pinned_paths
        assert not future.done() and adapter.pending_upload_count == 1
        retention.prune()
        assert first.exists() and second.exists()
    finally:
        release.set()
        future.result(timeout=20)
        pool.shutdown()
    adapter.wait_for_uploads()
    assert adapter.latest_local_complete_step == adapter.latest_remote_complete_step == 2
    assert not first.exists() and second.exists() and not retention.pinned_paths
    assert _verify_checkpoint(adapter.latest_checkpoint())['checkpoint_meta']['step'] == 2
    adapter.log_step_metrics(2, {'loss': .25, 'self_loss': None, 'self_count': 0})
    result = adapter.finalize({'status': 'complete'})
    assert len(result['remote_checkpoints']) == 2 and (adapter.root_dir / 'result.json').exists()
    adapter.close()


def test_bundle_publish_separate_prefix_and_manifest_last(tmp_path, monkeypatch):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    model, _, _, kwargs = checkpoint_fixture(tmp_path)
    entered, release = threading.Event(), threading.Event()
    def block(event, source, destination):
        if event == 'before_manifest':
            assert (destination / 'weights').is_dir()
            entered.set()
            assert release.wait(20)
    remote = tmp_path / 'remote'
    adapter = PlatformAdapter(tmp_path / 'run', remote_mirror_dir=remote, upload_hook=block)
    source = adapter.publish_model_bundle(tmp_path / 'bundle', model,
        param_group_map=bundle_param_group_map(model), base_metadata={}, init_metadata={},
        tokenizer_plain_path=kwargs['tokenizer_plain_path'])
    assert entered.wait(10)
    try:
        assert not adapter.remote_bundles and adapter.latest_checkpoint() is None
        assert not list(remote.glob('bundles/**/manifest.json'))
    finally:
        release.set()
    result = adapter.finalize({'status': 'complete'})
    assert result['latest_remote_complete_step'] is None
    published = Path(result['remote_bundles'][0]['uri']).parent
    assert '/bundles/' in str(published)
    assert model_state_sha256(load_model_bundle(published)[0]) == model_state_sha256(model)
    assert load_model_bundle(source)[1] == load_model_bundle(published)[1]
    adapter.close()


@pytest.mark.parametrize('event', ['before_manifest', 'after_manifest'])
@pytest.mark.parametrize('kind', ['checkpoint', 'bundle'])
def test_failed_upload_never_commits_or_writes_success(tmp_path, monkeypatch, event, kind):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    fixture = checkpoint_fixture(tmp_path)
    def fail(at, source, destination):
        if at == event:
            raise OSError('injected upload interruption')
    adapter = PlatformAdapter(tmp_path / 'run', retention=LocalCheckpointRetention(tmp_path / 'checkpoints'),
                              remote_mirror_dir=tmp_path / 'remote', upload_hook=fail)
    if kind == 'checkpoint':
        adapter.submit_checkpoint(save_fixture(tmp_path / 'checkpoints', fixture))
    else:
        adapter.publish_model_bundle(tmp_path / 'bundle', fixture[0],
            param_group_map=bundle_param_group_map(fixture[0]), base_metadata={}, init_metadata={},
            tokenizer_plain_path=fixture[3]['tokenizer_plain_path'])
    with pytest.raises(OSError, match='interruption'):
        adapter.finalize({'status': 'complete'})
    assert adapter.latest_checkpoint() is None
    assert not (adapter.root_dir / 'result.json').exists() and adapter.latest_remote_complete_step is None
    with pytest.raises(OSError):
        adapter.close()


def test_late_attempt_cannot_replace_new_attempt(tmp_path, monkeypatch):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    fixture = checkpoint_fixture(tmp_path)
    entered, release = threading.Event(), threading.Event()
    def block(event, source, destination):
        if event == 'before_manifest':
            entered.set()
            assert release.wait(20)
    remote, root = tmp_path / 'remote', tmp_path / 'checkpoints'
    old = PlatformAdapter(tmp_path / 'old', retention=LocalCheckpointRetention(root), remote_mirror_dir=remote, upload_hook=block)
    path = save_fixture(root, fixture)
    old.submit_checkpoint(path)
    assert entered.wait(10)
    new = PlatformAdapter(tmp_path / 'new', retention=LocalCheckpointRetention(root), remote_mirror_dir=remote)
    try:
        new.submit_checkpoint(path, wait=True)
        selected = new.latest_checkpoint()
    finally:
        release.set()
    with pytest.raises(StaleUploadAttemptError):
        old.finalize({'status': 'complete'})
    assert new.latest_checkpoint() == selected
    assert len(json.loads((remote / 'runtime-control.json').read_text())['checkpoints']) == 1
    assert not (old.root_dir / 'result.json').exists()
    with pytest.raises(StaleUploadAttemptError):
        old.close()
    new.close()


def test_nonfinite_metrics_and_nonzero_rank_no_component_claim(tmp_path, monkeypatch):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    local = PlatformAdapter(tmp_path / 'local')
    local.log_step_metrics(0, {'empty_mean': None, 'count': 0})
    with pytest.raises(NonFiniteMetricError):
        local.log_step_metrics(1, {'loss': float('nan')})
    local.close()
    monkeypatch.setenv('QUESTRA_EXPERIMENT_ID', 'must-not-import-sdk')
    idle = PlatformAdapter(tmp_path / 'rank1', rank=1)
    idle.submit_checkpoint('does-not-exist')
    idle.publish_model_bundle('does-not-exist', None)
    idle.log_step_metrics(1, {'loss': float('nan')})
    idle.finalize({})
    idle.close()
    assert not (tmp_path / 'rank1').exists()


class FakeComponent:
    """SDK downloads payloads but returns its manifest separately."""
    attempt_id = 'sdk-attempt'
    def __init__(self, remote):
        self.remote, self.control, self.metrics = remote, {'checkpoints': []}, []
    def save_checkpoint(self, step, files, *, wait=False):
        assert wait and 'manifest.json' not in files
        assert all(Path(n).name == n for n in files)
        self.remote.mkdir()
        entries = []
        for name, source in files.items():
            shutil.copyfile(source, self.remote / name)
            entries.append(dict(name=name, size=source.stat().st_size, sha256=file_sha256(source)))
        manifest = dict(step=step, files=entries)
        (self.remote / 'manifest.json').write_text(json.dumps(manifest))
        self.control['checkpoints'].append(dict(step=step, uri=str(self.remote / 'manifest.json')))
        return manifest
    def _copy_checkpoint_file(self, uri, path, *, upload):
        assert not upload
        shutil.copyfile(uri, path)
    def _assert_current_attempt(self):
        return self.control
    def latest_checkpoint(self, directory=None):
        directory = Path(directory)
        directory.mkdir()
        manifest = json.loads((self.remote / 'manifest.json').read_text())
        for entry in manifest['files']:
            shutil.copyfile(self.remote / entry['name'], directory / entry['name'])
        return dict(manifest, directory=str(directory))
    def log_metric(self, key, value, step):
        if value == float('inf'):
            raise self.metric_error
        self.metrics.append((key, value, step))
    def flush_metrics(self):
        pass
    def write_result(self, result):
        self.result = result
    def close(self):
        pass


def test_component_payload_contract_download_manifest_and_exception_identity(tmp_path):
    fixture = checkpoint_fixture(tmp_path)
    path = save_fixture(tmp_path / 'checkpoints', fixture)
    component = FakeComponent(tmp_path / 'sdk-remote')
    adapter = PlatformAdapter(tmp_path / 'run', component=component, retention=LocalCheckpointRetention(tmp_path / 'checkpoints'))
    adapter.submit_checkpoint(path, wait=True)
    restored = adapter.latest_checkpoint(tmp_path / 'download')
    assert _verify_checkpoint(restored)['checkpoint_meta']['step'] == 2
    adapter.log_step_metrics(2, {'undefined': None, 'count': 0})
    assert component.metrics == [('count', 0, 2)]
    component.metric_error = RuntimeError('SDK original nonfinite exception')
    with pytest.raises(RuntimeError) as caught:
        adapter.log_step_metrics(2, {'loss': float('inf')})
    assert caught.value is component.metric_error
    adapter.finalize({'status': 'complete'})
    assert component.result['remote_checkpoints'][0]['uri'] == str(component.remote / 'manifest.json')
    adapter.close()


def test_frozen_optimizer_state_is_rejected_and_empty_state_roundtrips(tmp_path):
    model, groups, opt, kwargs = checkpoint_fixture(tmp_path)
    opt.state[model.b_to_self] = {}
    with pytest.raises(ValueError, match='frozen'):
        extract_optimizer_state_by_name(model, opt, groups)
    del opt.state[model.b_to_self]
    opt.state.clear()
    root = save_training_checkpoint(tmp_path / 'checkpoints', model, opt, groups, step=0, **kwargs)
    data = load_training_checkpoint(root)
    assert data['state_tensors'] == {} and data['optimizer_meta']['param_steps'] == {}
    target = data['model']
    target_groups = build_optimizer_param_groups(target, 'cold_start')
    target_opt = torch.optim.AdamW(target_groups, betas=(.9, .98))
    load_optimizer_state_by_name(target, target_opt, target_groups, data['state_tensors'], data['optimizer_meta'])
    assert all(not state for state in target_opt.state.values())
    assert target.b_to_self not in target_opt.state


@pytest.mark.parametrize('change_source', [True, False])
def test_changed_payload_never_publishes_manifest(tmp_path, monkeypatch, change_source):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    fixture = checkpoint_fixture(tmp_path)
    def mutate(event, source, destination):
        if event == 'before_manifest':
            path = (source if change_source else destination) / 'scheduler.json'
            data = bytearray(path.read_bytes())
            data[-2] ^= 1
            path.write_bytes(data)
    adapter = PlatformAdapter(tmp_path / 'run', retention=LocalCheckpointRetention(tmp_path / 'checkpoints'),
                              remote_mirror_dir=tmp_path / 'remote', upload_hook=mutate)
    adapter.submit_checkpoint(save_fixture(tmp_path / 'checkpoints', fixture))
    with pytest.raises(CheckpointIntegrityError, match='changed'):
        adapter.finalize({})
    assert not list((tmp_path / 'remote').glob('checkpoints/**/manifest.json'))
    assert adapter.latest_checkpoint() is None
    with pytest.raises(CheckpointIntegrityError):
        adapter.close()


class BundleComponent(FakeComponent):
    checkpoint_prefix = 's3://test/checkpoints'
    def __init__(self, remote):
        super().__init__(remote)
        self.copied = []
        self.manifests = []
    def _copy_checkpoint_file(self, uri, path, *, upload):
        assert '/bundles/' in uri
        target = self.remote / uri.removeprefix('s3://')
        if upload:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            self.copied.append(uri)
        else:
            shutil.copyfile(target, path)
    def _put_immutable(self, uri, body):
        # The real SDK issues S3 put_object with IfNoneMatch='*'.
        target = self.remote / uri.removeprefix('s3://')
        with target.open('xb') as stream:
            stream.write(body)
        self.manifests.append(uri)
    def save_checkpoint(self, *args, **kwargs):
        pytest.fail('bundle must never enter checkpoint publication')


def test_component_bundle_uses_sdk_transfer_and_immutable_manifest_separately(tmp_path):
    fixture = checkpoint_fixture(tmp_path)
    component = BundleComponent(tmp_path / 's3')
    adapter = PlatformAdapter(tmp_path / 'run', component=component)
    adapter.publish_model_bundle(tmp_path / 'bundle', fixture[0],
        param_group_map=bundle_param_group_map(fixture[0]), base_metadata={}, init_metadata={},
        tokenizer_plain_path=fixture[3]['tokenizer_plain_path'])
    result = adapter.finalize({'status': 'complete'})
    assert len(component.manifests) == 1
    assert any('/weights/model.safetensors' in p for p in component.copied)
    assert all(not p.endswith('/manifest.json') for p in component.copied)
    manifest_path = component.remote / component.manifests[0].removeprefix('s3://')
    assert model_state_sha256(load_model_bundle(manifest_path.parent)[0]) == model_state_sha256(fixture[0])
    assert result['remote_bundles'][0]['uri'] == component.manifests[0]
    assert result['remote_checkpoints'] == [] and result['latest_remote_complete_step'] is None
    adapter.close()


def _parity_fault_worker(rank, rendezvous, fault):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank,
                            world_size=2, timeout=timedelta(seconds=2))
    try:
        model = make_model(num_hidden_layers=1)
        groups = build_optimizer_param_groups(model, 'cold_start')
        opt = torch.optim.AdamW(groups, amsgrad=True)
        model.vocab_legacy.sum().backward()
        opt.step()
        kwargs = dict(plan_sha256='p', next_step=1, stage='cold_start', backend='reference', numerics={'dtype': 'float32'})
        verify_cross_rank_parity(model, opt, **kwargs)
        if rank == 0:
            if fault in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                opt.state[model.vocab_legacy][fault].view(-1)[0] += 1
            elif fault == 'betas':
                opt.param_groups[0]['betas'] = (.8, .95)
            elif fault in ('weight_decay', 'lr', 'initial_lr'):
                opt.param_groups[0][fault] = .123
            elif fault == 'config':
                model.config.head_chunk_size += 1
            else:
                kwargs[fault] = 'different'
        import time
        started = time.monotonic()
        with pytest.raises(DistributedStepAbortError, match='parity'):
            verify_cross_rank_parity(model, opt, **kwargs)
        assert time.monotonic() - started < 1
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('fault', ['exp_avg', 'exp_avg_sq', 'max_exp_avg_sq', 'weight_decay',
                                    'betas', 'lr', 'initial_lr', 'config', 'backend', 'numerics'])
def test_parity_checks_moments_groups_and_numerical_execution(tmp_path, fault, monkeypatch):
    import sys
    if sys.platform == 'darwin':
        monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo0')
    mp.spawn(_parity_fault_worker, args=(str(tmp_path / 'parity-store'), fault), nprocs=2, join=True)


@pytest.mark.parametrize('suppress_errors', [False, True])
@pytest.mark.parametrize('fault', ['upload', 'component', 'both'])
def test_close_drains_all_resources_and_preserves_first_error(tmp_path, capsys, suppress_errors, fault):
    upload_error, component_error = RuntimeError('adapter upload failed'), RuntimeError('SDK checkpoint failed')

    class Component:
        attempt_id = 'cleanup-attempt'
        def __init__(self):
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='test-sdk-checkpoint')
            self.future = self.executor.submit(self.checkpoint)
            self.metrics_closed = False
            atexit.register(self.close_at_exit)
        def checkpoint(self):
            if fault in ('component', 'both'):
                raise component_error
        def close_at_exit(self):
            raise AssertionError('explicit close must unregister this callback')
        def close(self):
            # Match SDK ordering: unregister first; a failed wait still releases resources.
            atexit.unregister(self.close_at_exit)
            try:
                self.future.result()
            finally:
                self.executor.shutdown(wait=True)
                self.metrics_closed = True

    component = Component()
    adapter = PlatformAdapter(tmp_path, component=component)
    def upload():
        if fault in ('upload', 'both'):
            raise upload_error
    adapter._enqueue(upload)
    if suppress_errors:
        adapter.close(suppress_errors=True)
    else:
        with pytest.raises(RuntimeError) as caught:
            adapter.close()
        assert caught.value is (component_error if fault == 'component' else upload_error)
    assert not adapter._pending and adapter._executor._shutdown and component.executor._shutdown
    assert component.metrics_closed
    assert all(not thread.is_alive() for pool in (adapter._executor, component.executor) for thread in pool._threads)
    stderr = capsys.readouterr().err
    if suppress_errors:
        if fault in ('upload', 'both'):
            assert 'adapter upload failed' in stderr
        if fault in ('component', 'both'):
            assert 'SDK checkpoint failed' in stderr
    elif fault == 'both':
        assert 'SDK checkpoint failed' in stderr


def test_parity_normalizes_scheduler_and_controls_and_rejects_nonfinite():
    model = Toy()
    optimizer = toy_optimizer(model)
    kwargs = dict(plan_sha256='p', next_step=0, stage='cold_start')
    payload = verify_cross_rank_parity(model, optimizer, **kwargs,
        scheduler_state={'warmup_tokens': torch.tensor(12)}, training_controls={'schedule': (1, 2)})
    assert payload['scheduler_state'] == {'warmup_tokens': 12}
    assert payload['training_controls'] == {'schedule': [1, 2]}
    for field in ('scheduler_state', 'training_controls'):
        with pytest.raises(DistributedStepAbortError, match='parity'):
            verify_cross_rank_parity(model, optimizer, **kwargs, **{field: {'value': float('nan')}})


def test_corrupt_destination_quarantined_valid_destination_never_overwritten(tmp_path):
    fixture = checkpoint_fixture(tmp_path)
    root = tmp_path / 'checkpoints'
    destination = save_fixture(root, fixture)
    manifest_bytes = (destination / 'manifest.json').read_bytes()
    with pytest.raises(FileExistsError):
        save_fixture(root, fixture)
    assert (destination / 'manifest.json').read_bytes() == manifest_bytes
    (destination / 'manifest.json').unlink()
    with pytest.warns(RuntimeWarning, match='isolated corrupt'):
        assert save_fixture(root, fixture) == destination
    isolated, = root.glob('corrupt_step_000000000002_*')
    assert not (isolated / 'manifest.json').exists()
    assert _verify_checkpoint(destination)['checkpoint_meta']['step'] == 2


class RemoteBytesComponent:
    attempt_id = 'remote-byte-test'
    checkpoint_prefix = 's3://test-bucket/checkpoints'

    def __init__(self, *, streaming, corrupt):
        self.storage, self.control, self.read_sizes = {}, {'checkpoints': []}, []
        self.corrupt = corrupt
        self.closed_bodies = 0
        if streaming:
            self.s3 = self

    def _copy_checkpoint_file(self, uri, path, *, upload):
        if upload:
            data = bytearray(path.read_bytes())
            if self.corrupt:
                data[-1] ^= 1
            self.storage[uri] = bytes(data)
        else:
            path.write_bytes(self.storage[uri])

    def get_object(self, *, Bucket, Key):
        import io
        component = self
        class Body(io.BytesIO):
            def read(self, size=-1):
                assert 0 < size <= 1024 * 1024  # never buffer an entire weight file
                component.read_sizes.append(size)
                return super().read(size)
            def close(self):
                component.closed_bodies += 1
                super().close()
        return {'Body': Body(self.storage[f's3://{Bucket}/{Key}'])}

    def _assert_current_attempt(self):
        return self.control

    def _put_immutable(self, uri, data):
        assert uri not in self.storage
        self.storage[uri] = data

    def save_checkpoint(self, step, files, *, wait):
        assert wait
        prefix = self.checkpoint_prefix + f'/step_{step:012d}'
        entries = []
        for name, path in files.items():
            self._copy_checkpoint_file(prefix + '/' + name, path, upload=True)
            entries.append(dict(name=name, size=path.stat().st_size, sha256=file_sha256(path)))
        manifest = dict(step=step, files=entries)
        uri = prefix + '/manifest.json'
        self._put_immutable(uri, json.dumps(manifest).encode())
        self.control['checkpoints'].append(dict(step=step, uri=uri))
        return manifest

    def flush_metrics(self):
        pass

    def write_result(self, result):
        self.result = result

    def close(self):
        pass


@pytest.mark.parametrize('kind', ['bundle', 'checkpoint'])
@pytest.mark.parametrize('streaming', [False, True])
@pytest.mark.parametrize('corrupt', [False, True])
def test_component_remote_bytes_verified_before_adapter_acceptance(tmp_path, kind, streaming, corrupt):
    fixture = checkpoint_fixture(tmp_path)
    component = RemoteBytesComponent(streaming=streaming, corrupt=corrupt)
    adapter = PlatformAdapter(tmp_path / 'run', component=component,
                              retention=LocalCheckpointRetention(tmp_path / 'checkpoints'))
    if kind == 'bundle':
        adapter.publish_model_bundle(tmp_path / '#2.5', fixture[0],
            param_group_map=bundle_param_group_map(fixture[0]), base_metadata={},
            init_metadata={'starting_point': '#2.5'}, tokenizer_plain_path=fixture[3]['tokenizer_plain_path'])
    else:
        adapter.submit_checkpoint(save_fixture(tmp_path / 'checkpoints', fixture))
    if corrupt:
        with pytest.raises(CheckpointIntegrityError, match='remote payload'):
            adapter.finalize({'status': 'complete'})
        assert not (adapter.root_dir / 'result.json').exists()
        assert not hasattr(component, 'result')
        assert adapter.remote_checkpoints == adapter.remote_bundles == []
        if kind == 'bundle':
            assert not any(uri.endswith('/manifest.json') for uri in component.storage)
        with pytest.raises(CheckpointIntegrityError):
            adapter.close()
    else:
        result = adapter.finalize({'status': 'complete'})
        entries = result['remote_bundles' if kind == 'bundle' else 'remote_checkpoints']
        assert len(entries) == 1
        if kind == 'bundle':
            assert '/sp_2_5-' in entries[0]['uri']
        adapter.close()
    if streaming:
        assert component.read_sizes and component.closed_bodies > 0
