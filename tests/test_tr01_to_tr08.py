"""Real-vocabulary CLI, replicated updates, crash recovery and publication acceptance."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from questra_core.bundle import load_model_bundle, model_state_sha256, save_model_bundle
from questra_core.config import QuestraConfig
from questra_core.init_route_a import initialize_route_a_from_qwen3, clone_with_open_gates, file_sha256
from questra_core.protocol import LossDomain
from questra_data.schemas import DOCUMENTS_SCHEMA, DEMONSTRATIONS_SCHEMA, write_parquet_table
from questra_training.checkpointing import (CheckpointIntegrityError, LocalCheckpointRetention,
    _verify_checkpoint, load_training_checkpoint, find_latest_valid_checkpoint)
from questra_training.dataset import build_tiny_compliant_dataset, DatasetReader
from questra_training.param_groups import bundle_param_group_map, build_optimizer_param_groups, audit_param_groups
from questra_training.platform_adapter import PlatformAdapter, StaleUploadAttemptError
from questra_training.recipe import TrainingRecipe, PARAM_GROUP_SPECS
from questra_training.trainer import Trainer, TrainingInterrupted, create_update_plan
from test_model_and_init import make_base_state

ENGINEERING = Path(__file__).resolve().parents[1]
CLI = ENGINEERING / '.venv/bin/questra-train'


@pytest.fixture(autouse=True)
def standalone(monkeypatch):
    for key in list(os.environ):
        if key.startswith('QUESTRA_'):
            monkeypatch.delenv(key)
    for key in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'MASTER_ADDR', 'MASTER_PORT'):
        monkeypatch.delenv(key, raising=False)
    if sys.platform == 'darwin':
        monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo0')
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope='module')
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp('tr-real-vocab')
    dataset = build_tiny_compliant_dataset(root / 'dataset')
    config = QuestraConfig(num_hidden_layers=2, hidden_size=16, num_attention_heads=4,
        num_key_value_heads=2, head_dim=4, intermediate_size=32, r_qo=2, r_mod=2,
        r_gdn_gate=2, compute_dtype='float32')
    model, metadata = initialize_route_a_from_qwen3(make_base_state(config), config, boundary_token_ids=(1, 2, 3, 4))
    assert model.config.vocab_size == 151936
    save_model_bundle(root / 'init', model,
        param_group_map=bundle_param_group_map(model), base_metadata={'fixture': 'real vocabulary, reduced width'},
        init_metadata=metadata, tokenizer_plain_path=dataset / 'tokenizer_plain.json')
    return root


def recipe_for(root, source, **overrides):
    return TrainingRecipe(**(dict(init_bundle_dir=str(source / 'init'),
        checkpoints_dir=str(root / 'checkpoints'), bundles_dir=str(root / 'bundles'),
        output_result_path=str(root / 'result.json'), target_batch_world_tokens=50,
        checkpoint_every_steps=1, keep_local_checkpoints=3) | overrides))


def cli(*args, env=None, check=True):
    result = subprocess.run([str(CLI), *map(str, args)], env=env,
        cwd=ENGINEERING, text=True, capture_output=True, timeout=180)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.fixture(scope='module')
def cli_artifacts(source):
    root = source / 'cli'
    recipe = recipe_for(root, source)
    path = source / 'cli-recipe.json'
    recipe.to_json(path)
    env = {k: v for k, v in os.environ.items() if not k.startswith('QUESTRA_')}
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    run = cli('run', '--recipe', path, '--dataset-dir', source / 'dataset',
              '--experiment-id', 'tr-cli', env=env)
    result = json.loads((root / 'result.json').read_text())
    assert not (root / 'bundles/#2.5').exists()
    # Explicitly select the completed fixture for the standalone calibration test.
    calibration = cli('calibrate-bias', '--bundle-2-5', root / 'bundles/step_000000000003',
        '--dataset-dir', source / 'dataset', '--output-bundle-3', root / 'bundles/#3',
        '--m-max', 2, '--s-win-max', 4, '--device', 'cpu', '--seed', 19, '--report-path', root / 'calibration.json', env=env)
    return root, recipe, result, run, calibration


def test_tr01_standalone_cli_training_and_calibration(cli_artifacts, source):
    root, recipe, result, run, calibration = cli_artifacts
    assert run.returncode == calibration.returncode == 0
    assert result['stage_complete'] and result['completed_steps'] == result['total_steps'] == 3
    assert json.loads((root / 'bundles/#3/init_metadata.json').read_text())['source_starting_point'] == 'step_000000000003'
    cp = find_latest_valid_checkpoint(root / 'checkpoints')
    assert _verify_checkpoint(cp)['data_state']['next_step'] == 3
    for name in ('step_000000000003', '#3'):
        model, manifest = load_model_bundle(root / 'bundles' / name)
        assert model.config.vocab_size == 151936 and manifest['weights_files']
    rows = [json.loads(line) for line in (root / 'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in rows] == [1, 2, 3]
    assert all('loss.ce' in row['metrics'] for row in rows)
    assert all('/' not in key for row in rows for key in row['metrics'])
    report = json.loads((root / 'calibration.json').read_text())
    assert report['M1'] > 0 and report['M2'] > 0 and report['autonomous_step'] == 0
    assert not report['c09_full_eval_complete']
    assert json.loads(cli('verify-checkpoint', cp).stdout)['progress']['completed_steps'] == 3
    schema = json.loads(cli('schema').stdout)
    assert schema['properties']['init_mode']['enum'] == ['initialize_from', 'resume', 'auto']
    # The exact same run implementation also accepts coordinator config with no --recipe.
    trial = recipe_for(source / 'env-cli', source, max_steps=1)
    env = {k: v for k, v in os.environ.items() if not k.startswith('QUESTRA_')}
    env.update(OMP_NUM_THREADS='1', QUESTRA_CONFIG=json.dumps(
        dict(recipe=trial.to_dict(), dataset_dir=str(source / 'dataset'), experiment_id='tr-env')))
    assert cli('run', env=env).returncode == 0
    trial.init_mode = 'auto'
    trial.to_json(source / 'env-recipe.json')
    plan_file = source / 'plan.json'
    stats = json.loads(cli('plan', '--recipe', source / 'env-recipe.json', '--dataset-dir',
                          source / 'dataset', '--output', plan_file).stdout)
    assert stats['total_steps'] == 3 and plan_file.is_file()


def explicit_loss(model, seq):
    """Independent full-vocabulary logsumexp reference; one final backward per step."""
    out = model.forward_sequence(seq, backend='reference', gradient_checkpointing=False)
    logits = F.linear(out.g_hidden, model.vocab_legacy)
    returns = F.linear(out.g_hidden, model.vocab_switch[1:2]).squeeze(-1) + model.b_to_world
    losses = []
    for i, (target, domain) in enumerate(zip(seq.target_ids, seq.target_loss_domain)):
        if domain == LossDomain.WORLD_VDOC:
            losses.append(torch.logsumexp(logits[i], 0) - logits[i, target])
        elif domain == LossDomain.SELF_VSELF:
            z = torch.logsumexp(torch.cat((logits[i, :model.config.plain_vocab_size], returns[i:i+1])), 0)
            losses.append(z - (returns[i] if target == model.config.to_world_token_id else logits[i, target]))
    return torch.stack(losses).sum(), len(losses)


def compare_grads(a, b, atol=2e-6):
    assert a.keys() == b.keys()
    for name in a:
        if a[name] is None or b[name] is None:
            assert a[name] is b[name] is None, name
        else:
            torch.testing.assert_close(a[name], b[name], atol=atol, rtol=2e-4, msg=name)


def gradients(model):
    return {n: None if p.grad is None else p.grad.detach().cpu().clone() for n, p in model.named_parameters()}


def test_tr02_single_update_matches_one_combined_backward(source, tmp_path):
    recipe = recipe_for(tmp_path, source, target_batch_world_tokens=1000, max_steps=1, max_grad_norm=.07)
    with Trainer(recipe, source / 'dataset', backend='reference') as trainer:
        reference = copy.deepcopy(trainer.model)
        groups = build_optimizer_param_groups(reference, 'cold_start')
        optimizer = torch.optim.AdamW(groups, betas=recipe.betas, eps=recipe.eps)
        plan = trainer.plan.steps[0]
        assert len(plan.window_ids) == 6
        sequences = [trainer.reader.compile_cold_start(wid) for wid in plan.window_ids]
        c = trainer.model.config
        assert any(c.eos_token_id in s.target_ids for s in sequences)
        assert any(c.to_self_token_id in s.target_ids and c.to_world_token_id in s.target_ids for s in sequences)
        assert any(not s.self_token_ids for s in sequences)
        assert any(sum(s.target_m_sup) < len(s.target_ids) for s in sequences)
        losses, counts = zip(*(explicit_loss(reference, seq) for seq in sequences))
        loss = torch.stack(losses).sum()
        denominator = sum(counts)
        assert denominator == plan.sup_tokens
        (loss / denominator).backward()
        norm_before = torch.nn.utils.clip_grad_norm_(reference.parameters(), recipe.max_grad_norm)
        norm_after = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in reference.parameters() if p.grad is not None]))
        lr = trainer.scheduler.multiplier_at(plan.train_world_target_tokens)
        for group in optimizer.param_groups:
            group['lr'] *= lr
        optimizer.step()
        # Ambient autocast must never leak into backward or checkpoint recomputation.
        with torch.autocast('cpu', dtype=torch.bfloat16):
            metrics = trainer.step()
        assert metrics['loss_sum'] == pytest.approx(float(loss.detach()), abs=2e-4)
        assert metrics['sup_target_count'] == denominator
        assert metrics['grad_norm_before_clip'] == pytest.approx(float(norm_before), rel=2e-5)
        assert metrics['grad_norm_after_clip'] == pytest.approx(float(norm_after), rel=2e-5)
        compare_grads(gradients(trainer.model), gradients(reference))
        for (name, p), (_, q) in zip(trainer.model.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(p, q, atol=2e-6, rtol=1e-5, msg=name)


def _snapshot(trainer):
    return dict(weights={n: p.detach().cpu().clone() for n, p in trainer.model.named_parameters()},
        grads=gradients(trainer.model), steps={n: int(trainer.optimizer.state[p]['step'])
            for n, p in trainer.model.named_parameters() if trainer.optimizer.state.get(p)},
        moments={n: {k: v.detach().cpu().clone() for k, v in trainer.optimizer.state[p].items()
                     if k != 'step'} for n, p in trainer.model.named_parameters() if trainer.optimizer.state.get(p)},
        scheduler=trainer.scheduler.state_dict(), lrs={g['name']: g['lr'] for g in trainer.optimizer.param_groups},
        metrics=trainer.last_metrics, completed_steps=trainer.completed_steps)


def _train_worker(rank, world_size, rendezvous, recipe_data, dataset, output, fault=None):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=world_size, init_method='file://' + rendezvous)
    try:
        recipe = TrainingRecipe.from_dict(recipe_data)
        with Trainer(recipe, dataset, experiment_id='tr-mp', backend='reference') as trainer:
            consumed = []
            load = trainer.reader.load_cold_start
            def record_windows(ids):
                consumed.extend(ids)
                return load(ids)
            trainer.reader.load_cold_start = record_windows
            if fault == 'microbatch':
                import questra_training.trainer as module
                def die(*a, **kw):
                    os._exit(77)
                if rank == 0:
                    module.compute_cold_start_window_loss = die
            elif fault == 'after_update':
                trainer.step()
                os._exit(78)
            elif fault == 'during_save':
                import questra_training.checkpointing as module
                real = module._write_json
                def die(path, value):
                    if Path(path).name == 'manifest.json.tmp':
                        os._exit(79)
                    return real(path, value)
                if rank == 0:
                    module._write_json = die
            elif fault == 'one_rank_error':
                import questra_training.trainer as module
                if rank == 0:
                    def fail(*a, **kw):
                        raise RuntimeError('injected rank-local forward failure')
                    module.compute_cold_start_window_loss = fail
            elif fault == 'signal':
                real_step = trainer.step
                def stop_after_step():
                    result = real_step()
                    if rank == world_size - 1:
                        trainer.request_stop(signal.SIGTERM)
                    return result
                trainer.step = stop_after_step
            try:
                trainer.run()
            except TrainingInterrupted as exc:
                assert fault == 'signal' and exc.exit_code == 143
                assert not Path(recipe.output_result_path).exists()
            except RuntimeError as exc:
                if fault != 'one_rank_error':
                    raise
                assert 'failure' in str(exc) or 'another rank' in str(exc)
                assert trainer.completed_steps == 0 and not trainer.optimizer.state
                return
            if rank == 0:
                torch.save(_snapshot(trainer), output + '.pt')
            Path(output + f'.rank{rank}.json').write_text(json.dumps(dict(
                sha=model_state_sha256(trainer.model), consumed=consumed,
                steps={n: int(trainer.optimizer.state[p]['step']) for n, p in trainer.model.named_parameters()
                       if trainer.optimizer.state.get(p)},
                local_windows=[len(__import__('questra_training.plan', fromlist=['assign_step_windows_lpt'])
                    .assign_step_windows_lpt(s, trainer.meta_map, world_size)[rank])
                    for s in trainer.plan.steps[:trainer.completed_steps]])))
    finally:
        dist.destroy_process_group()


def spawn_run(root, recipe, source, world_size, tag, fault=None):
    output = str(root / tag)
    mp.spawn(_train_worker, args=(world_size, str(root / (tag + '-store')),
        recipe.to_dict(), str(source / 'dataset'), output, fault), nprocs=world_size, join=True)
    if fault == 'one_rank_error':
        return
    rows = [json.loads(Path(output + f'.rank{i}.json').read_text()) for i in range(world_size)]
    assert len({r['sha'] for r in rows}) == 1  # includes the empty rank, byte for byte
    assert all(r['steps'] == rows[0]['steps'] for r in rows)
    return torch.load(output + '.pt', weights_only=True), rows


def compare_snapshots(a, b):
    assert a['scheduler'] == b['scheduler'] and a['steps'] == b['steps'] and a['lrs'] == b['lrs']
    for name in a['weights']:
        torch.testing.assert_close(a['weights'][name], b['weights'][name], atol=1e-5, rtol=1e-5, msg=name)
    compare_grads(a['grads'], b['grads'], atol=1e-5)
    for name in a['moments']:
        for key in a['moments'][name]:
            torch.testing.assert_close(a['moments'][name][key], b['moments'][name][key], atol=1e-5, rtol=1e-5)


def test_tr03_real_one_two_four_processes_and_empty_rank(source, tmp_path):
    states = []
    for world_size in (1, 2, 4):
        recipe = recipe_for(tmp_path / str(world_size), source, max_steps=2)
        result, rows = spawn_run(tmp_path, recipe, source, world_size, f'equiv-{world_size}')
        states.append(result)
        assert result['metrics']['sup_target_count'] > 0
        if world_size == 4:
            assert rows[3]['local_windows'][0] == 0
    for result in states[1:]:
        compare_snapshots(states[0], result)
    # Ordinary rank-local exceptions must abort every rank, rather than hang in metrics.
    recipe = recipe_for(tmp_path / 'error', source, max_steps=1)
    spawn_run(tmp_path, recipe, source, 2, 'error', fault='one_rank_error')


@pytest.mark.parametrize('opened', [False, True])
def test_tr04_trainer_gradient_paths_with_and_without_recomputation(source, tmp_path, opened):
    initial, manifest = load_model_bundle(source / 'init')
    if opened:
        initial = clone_with_open_gates(initial)
    bundle = tmp_path / 'open-init'
    save_model_bundle(bundle, initial,
        param_group_map=bundle_param_group_map(initial), base_metadata=manifest['base_model'], init_metadata={},
        tokenizer_plain_path=source / 'dataset/tokenizer_plain.json')
    states = []
    for enabled in (False, True):
        recipe = recipe_for(tmp_path / str(enabled), source, init_bundle_dir=str(bundle),
                            target_batch_world_tokens=1000, gradient_checkpointing=enabled)
        with Trainer(recipe, source / 'dataset') as trainer:
            trainer.step()
            states.append(_snapshot(trainer))
            names = gradients(trainer.model)
            assert names['b_to_self'] is names['vocab_reserved'] is None
            assert names['layers.0.gs_gate_b'] is not None
            assert names['layers.0.gdn.alpha_gg'] is not None
            assert names['layers.0.mod.up.weight'] is not None
            if opened:
                assert names['layers.0.gdn.q_proj.weight'].abs().sum() > 0
                assert names['layers.0.gs_q_a.weight'].abs().sum() > 0
            else:
                assert torch.count_nonzero(names['layers.0.gdn.q_proj.weight']) == 0
    compare_snapshots(*states)


def _split_short_windows(dataset):
    """Legal unit-boundary windows make one fixed tiny corpus support >12 updates."""
    docs_path = dataset / 'documents/train_cold_start/part-00000.parquet'
    demos_path = dataset / 'demonstrations/train_cold_start/part-00000.parquet'
    docs = pq.ParquetFile(docs_path).read().to_pylist()
    demos = {r['window_id']: r for r in pq.ParquetFile(demos_path).read().to_pylist()}
    rows, demonstrations = [], []
    for row in docs:
        demo = demos[row['window_id']]
        # Keep the original multiwindow demonstration document intact.
        if row['total_windows'] > 1:
            rows.append(row)
            demonstrations.append(demo)
            continue
        for i, unit in enumerate(row['units']):
            wid = row['window_id'] + f':short{i}'
            rows.append(dict(row, window_id=wid, window_index=i, total_windows=row['n_units'],
                is_doc_end=i == row['n_units'] - 1, units=[dict(unit, unit_id=0)], n_units=1,
                n_world_tokens=unit['n_tokens'], utf8_bytes=unit['utf8_bytes']))
            demonstrations.append(dict(demo, window_id=wid))
    write_parquet_table(rows, DOCUMENTS_SCHEMA, docs_path, ['window_id'])
    write_parquet_table(demonstrations, DEMONSTRATIONS_SCHEMA, demos_path, ['window_id'])
    path = dataset / 'dataset_manifest.json'
    manifest = json.loads(path.read_text())
    for payload in (docs_path, demos_path):
        manifest['files_sha256'][payload.relative_to(dataset).as_posix()] = file_sha256(payload)
    manifest['splits_summary']['train_cold_start']['n_windows'] = len(rows)
    path.write_text(json.dumps(manifest))


def test_cold_start_refuses_nonzero_frozen_bias(source, tmp_path, monkeypatch):
    from questra_training import trainer as module
    load = module.load_model_bundle

    def with_calibrated_bias(path):
        model, manifest = load(path)
        with torch.no_grad():
            model.b_to_self.fill_(1.)
        return model, manifest

    monkeypatch.setattr(module, 'load_model_bundle', with_calibrated_bias)
    with pytest.raises(ValueError, match='b_to_self frozen at zero'):
        Trainer(recipe_for(tmp_path, source), source / 'dataset')


def assert_bias_frozen(trainer):
    b = trainer.model.b_to_self
    assert not b.requires_grad and b.item() == 0.0 and b.grad is None
    assert all(b is not p for group in trainer.optimizer.param_groups for p in group['params'])
    assert b not in trainer.optimizer.state


def test_tr05_fixed_corpus_overfit_and_strict_bias_freeze(source, tmp_path):
    dataset = build_tiny_compliant_dataset(tmp_path / 'data')
    _split_short_windows(dataset)
    reader = DatasetReader(dataset)  # runs the real ten-rule validator
    overrides = {name: dict(lr=.005) for name in PARAM_GROUP_SPECS if name != 'bias_to_self'}
    recipe = recipe_for(tmp_path / 'run', source, recipe_kind='overfit',
        target_batch_world_tokens=1, group_overrides=overrides, backbone_lr_override=.05,
        checkpoint_every_steps=6, checkpoint_every_world_tokens=30)
    def mean_loss(model):
        with torch.no_grad():
            values = [explicit_loss(model, reader.compile_cold_start(w)) for w in reader.documents('train_cold_start')]
            return sum(float(v) for v, _ in values) / sum(n for _, n in values)
    with Trainer(recipe, dataset) as trainer:
        initial = mean_loss(trainer.model)
        audit_step = trainer.step
        losses = []
        def step():
            assert_bias_frozen(trainer)
            metrics = audit_step()
            assert_bias_frozen(trainer)
            losses.append(metrics['loss/ce'])
            return metrics
        trainer.step = step
        result = trainer.run()
        final = mean_loss(trainer.model)
        assert result['completed_steps'] >= 12
        assert final < initial - .3, (initial, final, losses)
        checkpoint = trainer.last_checkpoint
    ckpt = load_training_checkpoint(checkpoint)
    assert not ckpt['model'].b_to_self.requires_grad and ckpt['model'].b_to_self.item() == 0.0
    assert 'b_to_self' not in ckpt['optimizer_meta']['param_steps']
    recipe.init_mode = 'resume'
    with Trainer(recipe, dataset) as trainer:
        assert_bias_frozen(trainer)
        assert mean_loss(trainer.model) == final
    # Cold start exports step-numbered bundles, including the final update.
    assert len(list((tmp_path / 'run/bundles').iterdir())) > 1


def test_tr06_crashes_and_two_four_one_process_continuation(source, tmp_path):
    recipe = recipe_for(tmp_path / 'resume', source, target_batch_world_tokens=1, max_steps=1,
                        keep_local_checkpoints=8)
    first, first_rows = spawn_run(tmp_path, recipe, source, 2, 'start')
    assert first['completed_steps'] == 1
    plan = _verify_checkpoint(find_latest_valid_checkpoint(recipe.checkpoints_dir))['update_plan']
    assert first['scheduler']['total_world_tokens'] == plan['total_world_tokens']
    assert first['scheduler']['cum_world_tokens'] < plan['total_world_tokens']
    recipe.init_mode = 'resume'
    recipe.max_steps = 3
    for fault in ('microbatch', 'after_update', 'during_save'):
        with pytest.raises(mp.ProcessExitedException):
            spawn_run(tmp_path, recipe, source, 2, fault, fault=fault)
        assert _verify_checkpoint(find_latest_valid_checkpoint(recipe.checkpoints_dir))['progress']['completed_steps'] == 1
        assert not Path(recipe.output_result_path).exists()
    # A formal-looking but uncommitted directory must never become the selected cursor.
    debris = Path(recipe.checkpoints_dir) / 'step_999999999999'
    debris.mkdir()
    (debris / 'model.safetensors').write_bytes(b'interrupted write')
    with pytest.warns(RuntimeWarning):
        # Warnings from spawned ranks are on child stderr; assert selection in parent too.
        assert find_latest_valid_checkpoint(recipe.checkpoints_dir).name.endswith('001')
    second, second_rows = spawn_run(tmp_path, recipe, source, 4, 'resume-four')
    assert second['completed_steps'] == 3
    recipe.max_steps = None
    final, final_rows = spawn_run(tmp_path, recipe, source, 1, 'resume-one')
    consumed = [wid for row in first_rows + second_rows + final_rows for wid in row['consumed']]
    planned = [wid for step in plan['steps'] for wid in step['window_ids']]
    assert sorted(consumed) == sorted(planned) and len(consumed) == len(set(consumed))
    reference_recipe = recipe_for(tmp_path / 'reference', source, target_batch_world_tokens=1,
                                  keep_local_checkpoints=8)
    reference, _ = spawn_run(tmp_path, reference_recipe, source, 1, 'uninterrupted')
    compare_snapshots(final, reference)
    checkpoints = sorted(p for p in Path(recipe.checkpoints_dir).glob('step_*') if (p / 'manifest.json').exists())
    assert [_verify_checkpoint(p)['progress']['completed_steps'] for p in checkpoints] == list(range(1, 7))
    assert sum(len(s['window_ids']) for s in plan['steps']) == len({w for s in plan['steps'] for w in s['window_ids']})
    for step, path in enumerate(checkpoints, 1):
        data = _verify_checkpoint(path)
        assert data['data_state']['next_step'] == step
        assert data['scheduler']['cum_world_tokens'] == plan['steps'][step - 1]['cum_world_tokens_after']
    assert final['scheduler']['cum_world_tokens'] == plan['total_world_tokens']
    for change in ({'target_batch_world_tokens': 2}, {'stage': 'autonomous', 'recipe_kind': 'autonomous'}):
        bad = TrainingRecipe.from_dict(recipe.to_dict() | change)
        with pytest.raises(CheckpointIntegrityError, match='mismatch'):
            Trainer(bad, source / 'dataset', experiment_id='tr-mp')
    # One rank requests graceful stop; the entire group saves and reports no success.
    stopped = recipe_for(tmp_path / 'signal', source, target_batch_world_tokens=1)
    state, _ = spawn_run(tmp_path, stopped, source, 2, 'signal', fault='signal')
    assert state['completed_steps'] == 1 and not Path(stopped.output_result_path).exists()


def test_tr07_core_only_subprocess_loads_both_independent_bundles(cli_artifacts, source, tmp_path):
    root = cli_artifacts[0]
    reader = DatasetReader(source / 'dataset')
    seq = reader.compile_cold_start(next(iter(reader.documents('train_cold_start'))))
    inputs = tmp_path / 'sequence.json'
    inputs.write_text(json.dumps(asdict(seq)))
    expected = {}
    for name in ('step_000000000003', '#3'):
        model, _ = load_model_bundle(root / 'bundles' / name)
        with torch.no_grad():
            expected[name] = model.compute_vdoc_logits(model.forward_sequence(seq).g_hidden)
    torch.save(expected, tmp_path / 'expected.pt')
    code = '''
import importlib.abc, json, sys, torch
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'questra_training', 'questra_component'}:
            raise ImportError('forbidden dependency: ' + fullname)
sys.meta_path.insert(0, BlockTraining())
from questra_core.bundle import load_model_bundle
from questra_core.protocol import CompiledSequence
torch.set_num_threads(1)
seq = CompiledSequence(**json.load(open(sys.argv[2])))
expected = torch.load(sys.argv[3], weights_only=True)
for name in ('step_000000000003', '#3'):
    model, manifest = load_model_bundle(sys.argv[1] + '/' + name)
    with torch.no_grad():
        actual = model.compute_vdoc_logits(model.forward_sequence(seq).g_hidden)
    assert torch.equal(actual, expected[name]), name
assert not any(n.split('.')[0] in {'questra_training', 'questra_component'} for n in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code, str(root / 'bundles'), str(inputs),
                             str(tmp_path / 'expected.pt')], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'boto3' not in __import__('tomllib').loads((ENGINEERING / 'pyproject.toml').read_text())['project']['dependencies']


def test_tr08_remote_pins_backpressure_manifest_integrity_and_late_attempt(source, tmp_path):
    entered, release, pinned_second = threading.Event(), threading.Event(), threading.Event()
    def block(event, source, destination):
        if event == 'before_manifest' and source.name.endswith('001'):
            entered.set()
            assert release.wait(30)
    recipe = recipe_for(tmp_path / 'train', source, keep_local_checkpoints=1, max_steps=1)
    remote = tmp_path / 'remote'
    retention = LocalCheckpointRetention(recipe.checkpoints_dir, keep_last_n=1)
    adapter = PlatformAdapter(tmp_path / 'platform', retention=retention,
        remote_mirror_dir=remote, upload_hook=block)
    with Trainer(recipe, source / 'dataset', platform=adapter) as trainer:
        trainer.step()
        trainer._save()
        assert entered.wait(10)
        assert adapter.latest_checkpoint() is None
        assert not list(remote.glob('checkpoints/**/manifest.json'))
        first = trainer.last_checkpoint
        original_pin = retention.pin
        def pin(path):
            original_pin(path)
            if Path(path).name.endswith('002'):
                pinned_second.set()
        retention.pin = pin
        def produce():
            trainer.step()
            trainer._save()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(produce)
            try:
                assert pinned_second.wait(20)
                assert not future.done() and adapter.pending_upload_count == 1
                retention.prune()
                assert first.exists() and len(retention.pinned_paths) == 2
                assert not (adapter.root_dir / 'result.json').exists()
            finally:
                release.set()
            future.result(timeout=30)
        adapter.wait_for_uploads()
        assert not first.exists() and trainer.last_checkpoint.exists() and not retention.pinned_paths
        result = adapter.finalize({'status': 'complete'})
        assert result['latest_remote_complete_step'] == 2
        assert all(_verify_checkpoint(Path(e['uri']).parent) for e in result['remote_checkpoints'])
        cp = trainer.last_checkpoint
    adapter.close()
    # Crash after all payload bytes, before committing the manifest: fresh attempt ignores it.
    def interrupt(event, *args):
        if event == 'before_manifest':
            raise OSError('power loss before manifest')
    broken = PlatformAdapter(tmp_path / 'broken', retention=retention,
        remote_mirror_dir=tmp_path / 'broken-remote', upload_hook=interrupt)
    broken.submit_checkpoint(cp)
    with pytest.raises(OSError):
        broken.finalize({})
    assert not (broken.root_dir / 'result.json').exists()
    with pytest.raises(OSError):
        broken.close()
    fresh = PlatformAdapter(tmp_path / 'fresh', remote_mirror_dir=tmp_path / 'broken-remote')
    assert fresh.latest_checkpoint() is None
    fresh.close()
    # Same-size remote corruption is detected on selection, even with a committed manifest.
    current = PlatformAdapter(tmp_path / 'current', remote_mirror_dir=remote)
    chosen = current.latest_checkpoint()
    payload = chosen / 'scheduler.json'
    original = payload.read_bytes()
    payload.write_bytes(original[:-2] + bytes([original[-2] ^ 1]) + original[-1:])
    assert current.latest_checkpoint() != chosen
    payload.write_bytes(original)
    current.close()
    # An old worker arriving after a new attempt cannot commit its pointer or success result.
    entered.clear()
    release.clear()
    old = PlatformAdapter(tmp_path / 'old', retention=retention,
        remote_mirror_dir=tmp_path / 'late', upload_hook=lambda event, *args:
            (entered.set(), release.wait(30)) if event == 'before_manifest' else None)
    old.submit_checkpoint(cp)
    assert entered.wait(10)
    new = PlatformAdapter(tmp_path / 'new', retention=retention, remote_mirror_dir=tmp_path / 'late')
    new.submit_checkpoint(cp, wait=True)
    selected = new.latest_checkpoint()
    release.set()
    with pytest.raises(StaleUploadAttemptError):
        old.finalize({})
    assert new.latest_checkpoint() == selected and not (old.root_dir / 'result.json').exists()
    with pytest.raises(StaleUploadAttemptError):
        old.close()
    new.close()


def test_metric_keys_identical_offline_and_component(tmp_path):
    class Component:
        attempt_id = 'metrics'
        def log_metric(self, key, value, step):
            self.last = key, value, step
        def close(self):
            pass
    for component in (None, Component()):
        adapter = PlatformAdapter(tmp_path / str(component is None), component=component)
        try:
            adapter.log_step_metrics(1, {'diagnostics/layer_0/g_rms': 2})
            if component is not None:
                assert component.last == ('diagnostics.layer_0.g_rms', 2, 1)
            for key in ('', 'x' * 251, 'loss:ce', 'loss\nce'):
                with pytest.raises(ValueError, match='invalid metric key'):
                    adapter.log_step_metrics(2, {key: 1})
        finally:
            adapter.close()


def test_zero_target_step_advances_only_cursor(source, tmp_path):
    recipe = recipe_for(tmp_path, source)
    with Trainer(recipe, source / 'dataset') as trainer:
        meta = replace(next(iter(trainer.meta_map.values())), n_world_tokens=1, n_sup_tokens=0,
                       train_world_target_tokens=0)
        from questra_training.plan import build_update_plan
        trainer.plan = build_update_plan([meta], stage='cold_start', split=meta.split,
            plan_seed=recipe.plan_seed, dataset_manifest_sha256=trainer.reader.dataset_manifest_sha256,
            target_batch_world_tokens=1)
        trainer.meta_map = {meta.window_id: meta}
        initial = model_state_sha256(trainer.model)
        metrics = trainer.step()
        assert trainer.completed_steps == trainer.scheduler.committed_steps == 1
        assert trainer.scheduler.cum_world_tokens == 0 and trainer.skipped_zero_target_steps == 1
        assert metrics['sup_target_count'] == 0 and 'loss/ce' not in metrics
        assert not trainer.optimizer.state and model_state_sha256(trainer.model) == initial
        assert all(p.grad is None for p in trainer.model.parameters())


def test_torchrun_environment_initializes_owned_gloo_group(source, tmp_path):
    recipe = recipe_for(tmp_path, source, max_steps=1)
    env = {k: v for k, v in os.environ.items() if not k.startswith('QUESTRA_')}
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--rdzv-backend=c10d',
        '--rdzv-endpoint=127.0.0.1:0', '--local-addr=127.0.0.1', '--rdzv-id=tr-w5', '--nnodes=1', '--nproc-per-node=1', str(CLI), 'run', '--recipe', recipe.to_json(),
        '--dataset-dir', str(source / 'dataset'), '--device', 'cpu', '--distributed-backend', 'gloo'],
        text=True, capture_output=True, env=env, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(Path(recipe.output_result_path).read_text())
    assert summary['completed_steps'] == 1 and not summary['stage_complete']


def test_configure_pcie_nccl_env_respects_nvlink_and_explicit_override(monkeypatch):
    from questra_training.trainer import _configure_pcie_nccl_env
    class Result:
        def __init__(self, stdout):
            self.stdout = stdout
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: Result(''))
    env = {}
    _configure_pcie_nccl_env(env)
    assert env == {'NCCL_P2P_DISABLE': '1', 'NCCL_IB_DISABLE': '1', 'NCCL_CUMEM_ENABLE': '0'}
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: Result('GPU 0: NVIDIA H100\n\t Link 0: 26.562 GB/s\n'))
    nvlink_env = {}
    _configure_pcie_nccl_env(nvlink_env)
    assert nvlink_env == {}
    explicit = {'NCCL_P2P_DISABLE': '0'}
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('should not probe')))
    _configure_pcie_nccl_env(explicit)
    assert explicit == {'NCCL_P2P_DISABLE': '0'}


def test_resume_at_final_update_finishes_bundle_publication(source, tmp_path):
    recipe = recipe_for(tmp_path, source, target_batch_world_tokens=1000)
    with Trainer(recipe, source / 'dataset') as trainer:
        trainer.step()
        trainer._save()  # model/optimizer committed; process stopped before bundle/finalize
        expected = model_state_sha256(trainer.model)
    assert not (tmp_path / 'bundles').exists() and not (tmp_path / 'result.json').exists()
    recipe.init_mode = 'resume'
    for _ in range(2):
        with Trainer(recipe, source / 'dataset') as trainer:
            result = trainer.run()
            assert result['completed_steps'] == result['total_steps'] == 1
            assert result['latest_local_complete_step'] == 1 and result['stage_complete']
            assert len(result['local_bundles']) == 1
            assert model_state_sha256(load_model_bundle(result['local_bundles'][0])[0]) == expected
    assert not (tmp_path / 'bundles/#2.5').exists()
    metadata = json.loads((tmp_path / 'bundles/step_000000000001/init_metadata.json').read_text())
    assert metadata['starting_point'] == 'step_000000000001'


def _symmetric_failure_worker(rank, rendezvous, recipe_data, dataset, fault):
    from datetime import timedelta
    import time
    from questra_training.distributed import DistributedStepAbortError
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method='file://' + rendezvous,
                            timeout=timedelta(milliseconds=2000))
    try:
        with Trainer(TrainingRecipe.from_dict(recipe_data), dataset, backend='reference') as trainer:
            if fault == 'clip':
                original = torch.nn.utils.clip_grad_norm_
            elif fault == 'optimizer':
                original = trainer.optimizer.step
            else:
                original = trainer.scheduler.apply_step_lr
            phase_started = []
            failure = RuntimeError('injected single-rank ' + fault)
            def injected(*args, **kwargs):
                phase_started.append(time.monotonic())
                if rank == 0:
                    raise failure
                return original(*args, **kwargs)
            if fault == 'clip':
                torch.nn.utils.clip_grad_norm_ = injected
            elif fault == 'optimizer':
                trainer.optimizer.step = injected
            else:
                trainer.scheduler.apply_step_lr = injected
            try:
                with pytest.raises(RuntimeError) as caught:
                    trainer.step()
                elapsed = time.monotonic() - phase_started[0]
                assert elapsed < 1, f'{fault} took {elapsed * 1000:.0f}ms; must not wait for 2000ms timeout'
                if rank == 0:
                    assert caught.value is failure
                else:
                    assert isinstance(caught.value, DistributedStepAbortError)
                assert trainer.completed_steps == trainer.scheduler.committed_steps == trainer.scheduler.cum_world_tokens == 0
                assert not Path(trainer.recipe.output_result_path).exists()
                dist.barrier()  # the group is still healthy, rather than timed out
            finally:
                if fault == 'clip':
                    torch.nn.utils.clip_grad_norm_ = original
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('fault', ['clip', 'optimizer', 'scheduler'])
def test_single_rank_update_failure_aborts_both_ranks_before_commit(source, tmp_path, fault):
    recipe = recipe_for(tmp_path, source, max_steps=1)
    mp.spawn(_symmetric_failure_worker, args=(str(tmp_path / 'store'), recipe.to_dict(),
        str(source / 'dataset'), fault), nprocs=2, join=True)


def _control_parity_worker(rank, rendezvous, recipe_data, dataset, field):
    from datetime import timedelta
    import time
    import questra_training.trainer as module
    from questra_training.distributed import DistributedStepAbortError
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method='file://' + rendezvous,
                            timeout=timedelta(seconds=2))
    try:
        if rank == 1:
            recipe_data[field] = dict(warmup_ratio=.3, max_grad_norm=.01, max_steps=2,
                checkpoint_every_steps=2, checkpoint_every_world_tokens=100)[field]
        recipe = TrainingRecipe.from_dict(recipe_data)
        original = module.verify_cross_rank_parity
        durations = []
        def verify(*args, **kwargs):
            assert kwargs['next_step'] == kwargs['scheduler_state']['committed_steps'] == 0
            if field == 'warmup_ratio':
                assert kwargs['scheduler_state']['warmup_tokens'] == round(
                    kwargs['scheduler_state']['total_world_tokens'] * recipe.warmup_ratio)
            else:
                assert kwargs['training_controls'][field] == getattr(recipe, field)
            started = time.monotonic()
            try:
                return original(*args, **kwargs)
            finally:
                durations.append(time.monotonic() - started)
        module.verify_cross_rank_parity = verify
        try:
            with pytest.raises(DistributedStepAbortError, match='parity'):
                Trainer(recipe, dataset, backend='reference', device='cpu')
            assert len(durations) == 1 and durations[0] < 1
            assert not Path(recipe.output_result_path).exists()
            dist.barrier()  # Both ranks rejected configuration; the group never timed out.
        finally:
            module.verify_cross_rank_parity = original
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize('field', ['warmup_ratio', 'max_grad_norm', 'max_steps',
                                  'checkpoint_every_steps', 'checkpoint_every_world_tokens'])
def test_trainer_rejects_rank_control_mismatch_at_initialization(source, tmp_path, field):
    recipe = recipe_for(tmp_path, source, max_steps=3)
    mp.spawn(_control_parity_worker, args=(str(tmp_path / 'store'), recipe.to_dict(),
        str(source / 'dataset'), field), nprocs=2, join=True)


def test_trainer_initialization_preserves_error_when_cleanup_fails(source, tmp_path, monkeypatch, capsys):
    import questra_training.trainer as module
    failure = ValueError('initialization failed')
    class Component:
        attempt_id = 'init-failure'
        closed = False
        def close(self):
            self.closed = True
            raise RuntimeError('component close failed')
    component = Component()
    platform = PlatformAdapter(tmp_path, component=component)
    monkeypatch.setattr(module, 'PlatformAdapter', lambda *args, **kwargs: platform)
    def fail(*args):
        raise failure
    monkeypatch.setattr(Trainer, '_initialize', fail)
    with pytest.raises(ValueError) as caught:
        Trainer(recipe_for(tmp_path, source), source / 'dataset')
    assert caught.value is failure and component.closed and platform._executor._shutdown
    assert 'component close failed' in capsys.readouterr().err


def test_trainer_normal_exit_still_raises_background_error(source, tmp_path):
    failure = RuntimeError('background upload failed')
    with pytest.raises(RuntimeError) as caught:
        with Trainer(recipe_for(tmp_path, source), source / 'dataset') as trainer:
            platform = trainer.platform
            def fail():
                raise failure
            platform._enqueue(fail)
    assert caught.value is failure
    assert platform._executor._shutdown and not platform._pending
    assert all(not thread.is_alive() for thread in platform._executor._threads)
    assert not (tmp_path / 'result.json').exists()


def _uncaught_nonfinite_cli(source, output, rank, world_size, fault):
    """Executed as a real subprocess main; no harness catches rank zero's error."""
    from datetime import timedelta
    import atexit
    import math
    import questra_training.cli as cli_module
    import questra_training.trainer as trainer_module
    from questra_training.distributed import DistributedStepAbortError
    source, output = Path(source), Path(output)
    upload_failure = fault.startswith('upload_')
    torch.set_num_threads(1)
    if world_size > 1:
        dist.init_process_group('gloo', rank=rank, world_size=world_size,
            init_method='file://' + str(output / 'store'), timeout=timedelta(milliseconds=2000))

    class NonFiniteMetricError(ValueError):
        def __init__(self, key, step, report):
            self.key, self.step, self.report = key, step, report
            super().__init__(f'nonfinite {key} at {step}')

    class Component:
        attempt_id = 'nf-attempt'
        error = None
        def __init__(self):
            self._checkpoint_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='test-sdk-checkpoint')
            self._checkpoint_upload = None
            self.metrics_closed = False
            atexit.register(self._close_at_exit)
        def report(self, event):
            with (output / 'reports.jsonl').open('a') as stream:
                stream.write(json.dumps(event) + '\n')
        def log_metric(self, key, value, step):
            if not math.isfinite(value):
                self.report(dict(kind='nonfinite_metric', key=key, step=step))
                self.error = NonFiniteMetricError(key, step, self.report)
                raise self.error
        def report_progress(self, *args, **kwargs):
            pass
        def save_checkpoint(self, step, files, *, wait):
            assert upload_failure and step == 1 and wait
            def fail():
                raise RuntimeError('step 1 upload failure')
            self._checkpoint_upload = self._checkpoint_executor.submit(fail)
            return self.wait_for_checkpoint()
        def wait_for_checkpoint(self):
            future = self._checkpoint_upload
            if future is not None:
                try:
                    return future.result()
                finally:
                    self._checkpoint_upload = None
        def _close_at_exit(self):
            self.report(dict(kind='unexpected_atexit'))
            os._exit(70)
        def close(self):
            atexit.unregister(self._close_at_exit)
            try:
                self.wait_for_checkpoint()
            finally:
                self._checkpoint_executor.shutdown(wait=True)
                self.metrics_closed = True

    component = Component()
    previous = sys.excepthook
    def hook(kind, error, traceback):
        if isinstance(error, NonFiniteMetricError):
            assert error is component.error
            error.report(dict(kind='nonfinite_exit', key=error.key, step=error.step))
        previous(kind, error, traceback)
    sys.excepthook = hook
    recipe = recipe_for(output, source, max_steps=2 if upload_failure else 1)
    platform = PlatformAdapter(output / 'platform', component=component, rank=rank,
                               retention=LocalCheckpointRetention(recipe.checkpoints_dir))
    trainer_module.PlatformAdapter = lambda *args, **kwargs: platform
    trainers = []
    def train(recipe, dataset, **kwargs):
        with Trainer(recipe, dataset, backend='reference', device='cpu') as trainer:
            trainers.append(trainer)
            step = trainer.step
            def step_after_upload():
                if trainer.completed_steps == 1 and rank == 0:
                    # Finish the actual background failure without consuming the stored error.
                    assert len(platform._pending) == 1
                    with pytest.raises(RuntimeError, match='step 1 upload failure') as caught:
                        platform._pending[0].result(timeout=5)
                    assert platform._error is caught.value
                return step()
            if upload_failure:
                trainer.step = step_after_upload
            original = trainer_module.compute_cold_start_window_loss
            def loss(*args, **kwargs):
                result = original(*args, **kwargs)
                if rank == 0 and (fault == 'metric' or (fault == 'upload_metric' and trainer.completed_steps == 1)):
                    # Nonfinite loss with finite gradients must still reach the SDK.
                    result.total_loss_sum = result.total_loss_sum + float('nan')
                return result
            trainer_module.compute_cold_start_window_loss = loss
            if fault == 'gradient' and rank == world_size - 1:
                trainer.model.vocab_legacy.register_hook(lambda grad: grad * float('nan'))
            try:
                return trainer.run()
            except DistributedStepAbortError:
                assert rank != 0
                raise
            finally:
                expected_steps = (2 if fault == 'upload_only' else 1) if upload_failure else 0
                assert trainer.completed_steps == trainer.scheduler.committed_steps == expected_steps
                (output / f'rank{rank}.json').write_text(json.dumps(dict(completed_steps=trainer.completed_steps)))
    cli_module.run_training = train
    try:
        return cli_module.main(['run', '--recipe', recipe.to_json(), '--dataset-dir', str(source / 'dataset')])
    finally:
        assert trainers and trainers[0].platform is None
        if rank == 0:
            assert not platform._pending and platform._executor._shutdown and component.metrics_closed
            assert all(not thread.is_alive() for pool in (platform._executor, component._checkpoint_executor)
                       for thread in pool._threads)
            assert not any(thread.name.startswith(('questra-upload', 'test-sdk-checkpoint'))
                           for thread in threading.enumerate())
        else:
            component.close()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize('world_size', [1, 2])
@pytest.mark.parametrize('fault,key,step,completed', [('metric', 'total_loss_sum', 1, 0),
    ('gradient', 'grad_norm_before_clip', 1, 0), ('upload_metric', 'total_loss_sum', 2, 1),
    ('upload_only', None, None, 2)])
def test_uncaught_nonfinite_cli_reaches_sdk_exit_hook(source, tmp_path, world_size, fault, key, step, completed):
    code = '''
import sys
sys.path.insert(0, sys.argv[1])
from test_tr01_to_tr08 import _uncaught_nonfinite_cli
raise SystemExit(_uncaught_nonfinite_cli(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]))
'''
    children = [subprocess.Popen([sys.executable, '-c', code, str(ENGINEERING / 'tests'),
        str(source), str(tmp_path), str(rank), str(world_size), fault], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True) for rank in range(world_size)]
    try:
        outputs = [child.communicate(timeout=45) for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.communicate()
    assert all(child.returncode == 1 for child in children), outputs
    if key is not None:
        assert 'NonFiniteMetricError' in outputs[0][1], outputs
        reports = [json.loads(line) for line in (tmp_path / 'reports.jsonl').read_text().splitlines()]
        assert reports == [dict(kind=kind, key=key, step=step) for kind in ('nonfinite_metric', 'nonfinite_exit')]
    else:
        assert 'questra-train: step 1 upload failure' in outputs[0][1], outputs
        assert not (tmp_path / 'reports.jsonl').exists()
    if fault.startswith('upload_'):
        assert 'Questra platform cleanup failed' in outputs[0][1] and 'step 1 upload failure' in outputs[0][1]
        assert _verify_checkpoint(tmp_path / 'checkpoints/step_000000000001')['checkpoint_meta']['step'] == 1
    assert all('timed out' not in stderr.lower() for _, stderr in outputs)
    for rank in range(world_size):
        assert json.loads((tmp_path / f'rank{rank}.json').read_text())['completed_steps'] == completed
    assert not Path(tmp_path / 'result.json').exists()
    assert not Path(tmp_path / 'platform/result.json').exists()


@pytest.mark.parametrize('damage', ['byte_flip', 'missing_manifest'])
def test_resume_replays_corrupt_step_and_publishes_success(source, tmp_path, damage):
    recipe = recipe_for(tmp_path, source, max_steps=2, keep_local_checkpoints=8)
    with Trainer(recipe, source / 'dataset') as trainer:
        trainer.run()
    bad = Path(recipe.checkpoints_dir) / 'step_000000000002'
    if damage == 'byte_flip':
        weights = bad / 'model.safetensors'
        content = bytearray(weights.read_bytes())
        content[-1] ^= 1
        weights.write_bytes(content)
    else:
        (bad / 'manifest.json').unlink()
    recipe.init_mode, recipe.max_steps = 'auto', 3
    with pytest.warns(RuntimeWarning):
        with Trainer(recipe, source / 'dataset') as trainer:
            assert trainer.completed_steps == 1
            result = trainer.run()
    assert result['completed_steps'] == 3 and result['status'] == 'complete'
    assert result['stage_complete']
    assert json.loads(Path(recipe.output_result_path).read_text()) == result
    assert _verify_checkpoint(bad)['checkpoint_meta']['step'] == 2
    isolated, = Path(recipe.checkpoints_dir).glob('corrupt_step_000000000002_*')
    with pytest.raises(CheckpointIntegrityError):
        _verify_checkpoint(isolated)


def test_five_stage_reading_from_one_calibrated_bundle(cli_artifacts, source, tmp_path, monkeypatch):
    from questra_evaluation.periodic import run_with_periodic_evaluation
    from questra_sampling import sampler
    from questra_training.recipe import make_autonomous_recipe

    root, _, _, _, _ = cli_artifacts
    cold, _ = load_model_bundle(root / 'bundles/step_000000000003')
    calibrated, _ = load_model_bundle(root / 'bundles/#3')
    assert cold.b_to_self.item() == 0
    changed = [k for k, p in cold.state_dict().items() if not torch.equal(p, calibrated.state_dict()[k])]
    assert changed == ['b_to_self']
    report = json.loads((root / 'calibration.json').read_text())
    for stage in ('pass1', 'pass2'):
        assert report[stage]['fixed_pool_mean_fp32'] == pytest.approx(.2, abs=1e-7)

    traces = []
    original = sampler._Queue.run

    def record(queue):
        windows = original(queue)
        if queue.branched:
            traces.append(windows)
        else:
            assert all(not b.candidates for w in windows for b in w.boundaries)
        return windows

    monkeypatch.setattr(sampler._Queue, 'run', record)
    for label, weight in [('main', 1.), ('control', 0.)]:
        work = tmp_path / label
        recipe = make_autonomous_recipe(init_bundle_dir=str(root / 'bundles/#3'),
            checkpoints_dir=str(work / 'checkpoints'), bundles_dir=str(work / 'bundles'),
            output_result_path=str(work / 'result.json'), max_steps=1, checkpoint_every_world_tokens=1,
            num_candidates_k=2, lambda_act=weight, gradient_checkpointing=False)
        result = run_with_periodic_evaluation(recipe, source / 'dataset', evaluation_dir=work / 'eval',
                                              experiment_id='tiny', device='cpu', backend='reference')
        assert result['completed_steps'] == 1
        evaluation = json.loads((work / 'eval/tiny%2Fstep-1.json').read_text())
        assert evaluation['weight_version'] == 'tiny/step-1'
        assert set(evaluation['buckets']) == set('01234')
        assert all(v['bpb_w'] > 0 and 0 <= v['entry_rate'] <= 1 for v in evaluation['buckets'].values())
        assert set(p['bucket'] for p in evaluation['probes']) == set(range(5))
        assert all(isinstance(e['text'], str) for p in evaluation['probes'] for e in p['entries'])
        assert all(s['target_count'] > 0 for s in evaluation['slices'])
        if weight:
            main = traces.copy()
            traces.clear()
        else:
            assert main == traces
