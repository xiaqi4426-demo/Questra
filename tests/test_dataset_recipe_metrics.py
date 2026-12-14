"""W4 contract, exact supervision, loss/gradient and safe scalar reduction checks."""
import copy
from dataclasses import fields
import json
import math
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from questra_core.init_route_a import clone_with_open_gates
from questra_core.protocol import compile_cold_start_window, compile_autonomous_trajectory
from questra_data.plain_tokenizer import sha256_file
from questra_data.schemas import DOCUMENTS_SCHEMA, write_parquet_table
from questra_data.validator import validate_dataset
from questra_training.dataset import (DatasetReader, DatasetValidationError, WindowMeta, DEFAULT_LOCK,
                                      build_tiny_compliant_dataset)
from questra_training.recipe import (TrainingRecipe, make_cold_start_recipe, make_autonomous_recipe,
    make_overfit_recipe, make_perf_bench_recipe, recipe_json_schema)
from questra_training.loss_and_metrics import (ColdStartWindowLossOutput, StepMetricsAccumulator,
                                               compute_cold_start_window_loss)
from questra_training.plan import StepPlan, assign_step_windows_lpt
from test_model_and_init import make_model, remap_seq


@pytest.mark.parametrize('factory,kind,stage,batch,beta', [
    (make_cold_start_recipe, 'cold_start', 'cold_start', 16384, .98),
    (make_autonomous_recipe, 'autonomous', 'autonomous', 65536, .95),
    (make_overfit_recipe, 'overfit', 'cold_start', 16384, .98),
    (make_perf_bench_recipe, 'perf_bench', 'cold_start', 16384, .98)])
def test_recipe_presets_and_roundtrip(tmp_path, factory, kind, stage, batch, beta):
    recipe = factory(checkpoints_dir=str(tmp_path / 'checkpoints'), schedule_total_world_tokens=123456789,
                     max_steps=25, backbone_lr_override=1e-5,
                     group_overrides={'cross_attn_gate': {'lr': 2e-5, 'weight_decay': .01}})
    assert (recipe.recipe_kind, recipe.stage, recipe.target_batch_world_tokens) == (kind, stage, batch)
    assert recipe.betas == (.9, beta)
    assert recipe.schedule_total_world_tokens == 123456789 and recipe.max_steps == 25
    assert recipe.gradient_checkpointing and recipe.keep_local_checkpoints == 3
    assert recipe.run_seed == recipe.plan_seed == 20261206
    assert recipe.eps == 1e-8 and recipe.max_grad_norm == 1
    if stage == 'autonomous':
        assert recipe.warmup_ratio == 6.55 / 196.0
        assert recipe.decay_ratio == .2 and recipe.min_lr_ratio == .1
        assert recipe.checkpoint_every_world_tokens == 5_000_000
        assert recipe.lambda_act == 1 and recipe.num_candidates_k == 4
    else:
        assert (recipe.warmup_ratio, recipe.decay_ratio, recipe.min_lr_ratio) == (.065, .1, .2)
    assert TrainingRecipe.from_dict(recipe.to_dict()) == recipe
    assert TrainingRecipe.from_json(recipe.to_json()) == recipe
    path = tmp_path / 'recipe.json'
    recipe.to_json(path)
    assert TrainingRecipe.from_json(path) == recipe


def test_recipe_schema_and_initialization_guard(tmp_path):
    schema = recipe_json_schema()
    assert json.loads(json.dumps(schema)) == schema
    assert schema['$schema'] == 'https://json-schema.org/draft/2020-12/schema'
    assert not schema['additionalProperties']
    assert set(schema['properties']) == {f.name for f in fields(TrainingRecipe)}
    assert schema['properties']['betas']['maxItems'] == 2
    assert schema['properties']['init_mode']['default'] == 'initialize_from'
    assert schema['properties']['recipe_kind']['enum'] == ['cold_start', 'autonomous', 'overfit', 'perf_bench']
    checkpoints = tmp_path / 'checkpoints'
    checkpoints.mkdir()
    (checkpoints / 'existing').write_text('do not replace')
    with pytest.raises(ValueError, match='empty checkpoints_dir'):
        make_cold_start_recipe(checkpoints_dir=str(checkpoints))
    for mode in ('resume', 'auto'):
        assert make_cold_start_recipe(init_mode=mode, checkpoints_dir=str(checkpoints)).init_mode == mode


@pytest.mark.parametrize('bad', [
    {'unknown': 1}, {'recipe_kind': 'other'}, {'stage': 'other'}, {'recipe_kind': 'autonomous'},
    {'init_mode': 'other'}, {'target_batch_world_tokens': True}, {'max_steps': 0},
    {'schedule_total_world_tokens': 1.0}, {'run_seed': -1}, {'betas': [.9, 1.]},
    {'betas': [.9]}, {'eps': float('nan')}, {'lambda_act': float('inf')},
    {'gradient_checkpointing': 1}, {'backbone_lr_override': -1}, {'checkpoints_dir': ''},
    {'warmup_ratio': .9, 'decay_ratio': .2}, {'group_overrides': {'missing': {'lr': 1}}},
    {'group_overrides': {'cross_attn_gate': {'momentum': .9}}},
    {'group_overrides': {'cross_attn_gate': {'lr': True}}},
    {'group_overrides': {'bias_to_self': {'lr': 1e-5}}},
])
def test_recipe_rejects_bad_fields(bad):
    with pytest.raises(ValueError):
        TrainingRecipe.from_dict(bad)


@pytest.fixture
def tiny_dataset(tmp_path):
    return build_tiny_compliant_dataset(tmp_path / 'tiny')


def test_autonomous_lpt_accounts_for_cut_count_and_visible_prefix(tmp_path):
    reader = DatasetReader.__new__(DatasetReader)
    reader.dataset_dir = tmp_path
    reader._indexes = {}
    reader.m_max = 256
    rows = {}
    for name, cuts, first in [('a', 16, 480), ('b', 16, 512), ('c', 64, 128)]:
        sizes = [first] + [480 if cuts == 16 else 126] * (cuts - 1)
        sizes.append(8192 - sum(sizes))
        rows[name] = dict(window_id=name, window_index=0, document_id=name, split='train_autonomous',
            primary_bucket=0, sub_bucket=None, language='en', is_doc_end=False, is_core_letter=False,
            n_units=len(sizes), n_world_tokens=8192, utf8_bytes=8192,
            units=[dict(n_tokens=size) for size in sizes])
    directory = tmp_path / 'documents/train_autonomous'
    directory.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(list(rows.values())), directory / 'windows.parquet')
    metas = {m.window_id: m for m in reader.build_window_metas('train_autonomous')}
    step = StepPlan(0, tuple(rows), 24576, 24573, 24573, 3, 24576)
    assert assign_step_windows_lpt(step, metas, 2) == [['c'], ['b', 'a']]
    assert {m.train_world_target_tokens for m in metas.values()} == {8191}
    base = 8192 + 8191
    for meta in reader.build_window_metas('train_autonomous', K=4):
        assert meta.estimated_work_tokens - base == 4 * (metas[meta.window_id].estimated_work_tokens - base)
    reader.m_max += 256
    for meta in reader.build_window_metas('train_autonomous'):
        assert meta.estimated_work_tokens - metas[meta.window_id].estimated_work_tokens == (meta.n_units - 1) * 256


def test_scored_bytes_exclude_only_the_first_bpe_even_inside_utf8(tiny_dataset, monkeypatch):
    reader = DatasetReader(tiny_dataset)
    text = "🫠a"
    ids = reader.tokenizer.encode(text).ids
    # The locked tokenizer splits the four-byte character after two bytes.
    assert ids == [9284, 104, 254, 64]
    row = dict(window_id='split', is_doc_end=True, units=[
        dict(token_ids=ids, text_utf8=text.encode(), utf8_bytes=len(text.encode()))])
    monkeypatch.setattr(reader._document_index('train_cold_start'), 'load', lambda ids: [row])
    units = reader.documents('train_cold_start')['split']['units']
    cold = compile_cold_start_window(row)
    autonomous = compile_autonomous_trajectory(units, is_doc_end=True, insertions=[])
    assert cold.bpb_w_utf8_bytes == autonomous.bpb_w_utf8_bytes == 3


def test_planning_projects_only_counts_and_loading_preserves_request_order(tiny_dataset, monkeypatch):
    reader = DatasetReader(tiny_dataset, validate=False)
    for split in ('train_autonomous', 'train_cold_start'):
        path = tiny_dataset / 'documents' / split / 'part-00000.parquet'
        table = pq.ParquetFile(path).read()
        pq.write_table(table, path, row_group_size=1)
    reads = []
    original = pq.ParquetFile.read_row_group

    def track(shard, group, columns=None, **kwargs):
        reads.append((group, columns))
        return original(shard, group, columns=columns, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, 'read_row_group', track)
    for split in ('train_autonomous', 'train_cold_start'):
        reads.clear()
        metas = reader.build_window_metas(split)
        assert reads and all(columns is not None for _, columns in reads)
        nested = {column for _, columns in reads for column in columns
                  if column.startswith(('units', 'insertions'))}
        assert nested == ({'units.list.element.n_tokens'} if split == 'train_autonomous' else
                          {'insertions.list.element.unsupervised_prefix_tokens'})
        ids = [metas[-1].window_id, metas[0].window_id, metas[-1].window_id]
        reads.clear()
        assert [row['window_id'] for row in reader.load_documents(split, ids)] == ids
        assert reads == [(len(metas) - 1, None), (0, None)]


def test_real_tiny_dataset_and_exact_window_metas(tiny_dataset):
    report = validate_dataset(tiny_dataset, c01_lock_path=DEFAULT_LOCK)
    assert report.ok, report.issues
    reader = DatasetReader(tiny_dataset)
    assert reader.dataset_manifest_sha256 == sha256_file(tiny_dataset / 'dataset_manifest.json')
    assert (reader.m_max, reader.s_win_max) == (16, 64)
    assert reader.tokenizer_plain_path.is_file()
    for split in ('train_cold_start', 'train_autonomous', 'val_dev', 'val_confirm'):
        metas = reader.build_window_metas(split)
        assert [meta.window_id for meta in metas] == sorted(meta.window_id for meta in metas)
        assert set(meta.primary_bucket for meta in metas) == set(range(5))
        assert all(isinstance(meta, WindowMeta) for meta in metas)
        for meta in metas:
            row = reader.documents(split)[meta.window_id]
            compiled = (reader.compile_cold_start(meta.window_id) if split == 'train_cold_start' else
                        compile_autonomous_trajectory(row['units'], is_doc_end=row['is_doc_end'], insertions=[]))
            assert meta.window_index == row['window_index']
            assert meta.n_sup_tokens == sum(compiled.target_m_sup)
            assert meta.train_world_target_tokens == compiled.train_world_target_tokens
            assert meta.n_world_tokens == compiled.n_world_tokens
    cold = reader.documents('train_cold_start')
    assert {row['is_doc_end'] for row in cold.values()} == {False, True}
    assert any(demo['n_insertions'] == 0 for demo in reader.demonstrations.values())
    assert any(demo['n_insertions'] >= 2 and any(i['unsupervised_prefix_tokens'] > 0 for i in demo['insertions'])
               for demo in reader.demonstrations.values())
    core = [row for row in reader.documents('train_autonomous').values() if row['is_core_letter']]
    assert len(core) == 2 and all(row['is_doc_end'] and row['total_windows'] == 1 for row in core)
    assert len({row['doc_canonical_sha256'] for row in core}) == 1
    with pytest.raises(FileExistsError):
        build_tiny_compliant_dataset(tiny_dataset)


@pytest.mark.parametrize('damage', ['hash', 'family'])
def test_dataset_refuses_corruption_or_identity_leak(tiny_dataset, damage):
    if damage == 'hash':
        path = tiny_dataset / 'val_probe_ids.json'
        path.write_text(path.read_text() + '\n')
    else:
        reader = DatasetReader(tiny_dataset)
        train_family = next(iter(reader.documents('train_cold_start').values()))['family_id']
        path = tiny_dataset / 'documents/val_dev/part-00000.parquet'
        rows = pq.ParquetFile(path).read().to_pylist()
        rows[0]['family_id'] = train_family
        write_parquet_table(rows, DOCUMENTS_SCHEMA, path, ['window_id'])
        manifest_path = tiny_dataset / 'dataset_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        manifest['files_sha256'][path.relative_to(tiny_dataset).as_posix()] = sha256_file(path)
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetValidationError) as caught:
        DatasetReader(tiny_dataset)
    assert any(issue.rule == ('1' if damage == 'hash' else '5') for issue in caught.value.report.issues)
    assert 'rule ' in str(caught.value) and ' at ' in str(caught.value)


def _cold_sequence(doc_end=True, insertions=True):
    row = dict(window_id='loss', units=[dict(token_ids=[1, 2], utf8_bytes=2, first_token_bytes=1),
        dict(token_ids=[3, 4], utf8_bytes=2), dict(token_ids=[7], utf8_bytes=1)], is_doc_end=doc_end)
    demo = dict(window_id='loss', insertions=[
        dict(after_unit_id=0, self_token_ids=[5, 6], unsupervised_prefix_tokens=1),
        dict(after_unit_id=1, self_token_ids=[8, 9], unsupervised_prefix_tokens=0)] if insertions else [])
    return remap_seq(compile_cold_start_window(row, demo))


def _explicit_loss(model, seq):
    h = model.forward_sequence(seq, backend='reference').g_hidden
    logits = F.linear(h, model.vocab_legacy)
    to_world = F.linear(h, model.vocab_switch[1:2]).squeeze(-1) + model.b_to_world
    world, self_losses, content, returns, non_eos = [], [], [], [], []
    for i, (target, domain) in enumerate(zip(seq.target_ids, seq.target_loss_domain)):
        if domain == 'world_vdoc':
            value = torch.logsumexp(logits[i], dim=0) - logits[i, target]
            world.append(value)
            if target != model.config.eos_token_id:
                non_eos.append(value)
        elif domain == 'self_vself':
            plain = logits[i, :model.config.plain_vocab_size]
            target_logit = to_world[i] if target == model.config.to_world_token_id else logits[i, target]
            value = torch.logsumexp(torch.cat((plain, to_world[i:i+1])), dim=0) - target_logit
            self_losses.append(value)
            (returns if target == model.config.to_world_token_id else content).append(value)
    def total(values):
        return torch.stack(values).sum() if values else logits.new_zeros(())
    return total(world) + total(self_losses), list(map(total, (world, self_losses, content, returns, non_eos)))


@pytest.mark.parametrize('doc_end,insertions,freeze,checkpointing', [
    (True, True, True, False), (False, True, False, False),
    (True, False, True, False), (True, True, True, True)])
def test_window_loss_and_all_parameter_gradients(doc_end, insertions, freeze, checkpointing):
    model = clone_with_open_gates(make_model(num_hidden_layers=2))
    model.b_to_self.requires_grad_(not freeze)
    reference = copy.deepcopy(model)
    seq = _cold_sequence(doc_end, insertions)
    result = compute_cold_start_window_loss(model, seq, backend='reference',
                                            gradient_checkpointing=checkpointing)
    expected, parts = _explicit_loss(reference, seq)
    assert result.sup_target_count == sum(seq.target_m_sup)
    assert result.world_target_count == 4 + int(doc_end)
    assert result.bpb_w_target_tokens == 4 and result.bpb_w_utf8_bytes == 4
    if insertions:
        assert result.self_content_target_count == 3 and result.to_world_target_count == 2
        assert len(seq.target_ids) - result.sup_target_count == 3
    for actual, wanted in zip((result.world_vdoc_nll_sum, result.self_vself_nll_sum,
            result.self_content_nll_sum, result.to_world_nll_sum, result.world_non_eos_nll_sum), parts):
        torch.testing.assert_close(actual, wanted, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(result.total_loss_sum, expected, atol=2e-6, rtol=2e-6)
    assert result.bpb_w == pytest.approx(float(parts[4].detach()) / (4 * math.log(2)))
    result.total_loss_sum.backward()
    expected.backward()
    for (name, actual), (_, wanted) in zip(model.named_parameters(), reference.named_parameters()):
        assert (actual.grad is None) == (wanted.grad is None), name
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, wanted.grad, atol=2e-5, rtol=2e-4, msg=name)
    assert model.b_to_self.grad is None
    assert all(type(value) in (int, float) and math.isfinite(value) for value in result.diagnostics.values())
    assert result.diagnostics['empty_self_read_steps'] >= 1
    if not insertions:
        accumulator = StepMetricsAccumulator()
        accumulator.add(result)
        metrics = accumulator.compute()
        assert metrics['bpb_w'] == pytest.approx(result.bpb_w)
        assert metrics['bpb_w_nll_sum'] == pytest.approx(float(parts[4].detach()))
        assert metrics['self_vself_target_count'] == metrics['self_content_target_count'] == metrics['to_world_target_count'] == 0
        assert 'loss/self_vself_ce' not in metrics and 'loss/self_content_ce' not in metrics and 'loss/to_world_ce' not in metrics
        assert all(math.isfinite(value) for value in metrics.values())


def test_accumulator_sums_microbatches_and_undefined_bpb():
    model = make_model(num_hidden_layers=1)
    a = compute_cold_start_window_loss(model, _cold_sequence(), backend='reference')
    b = compute_cold_start_window_loss(model, _cold_sequence(insertions=False), backend='reference')
    b.bpb_w_utf8_bytes = 0
    assert b.bpb_w is None
    accumulator = StepMetricsAccumulator()
    accumulator.add(a)
    accumulator.add(b)
    metrics = accumulator.compute(distributed=False)
    assert metrics['sup_target_count'] == a.sup_target_count + b.sup_target_count
    assert metrics['loss/ce'] == pytest.approx(float((a.loss_sum + b.loss_sum).detach()) / metrics['sup_target_count'])
    assert metrics.get('bpb_w') is None
    assert metrics == accumulator.finalize(distributed=False)
    accumulator.reset()
    empty = accumulator.compute()
    assert empty['sup_target_count'] == 0 and 'loss/ce' not in empty and 'bpb_w' not in empty
    assert all(math.isfinite(value) for value in empty.values())


def _distributed_metrics_worker(rank, rendezvous):
    dist.init_process_group('gloo', rank=rank, world_size=2, init_method='file://' + rendezvous)
    try:
        accumulator = StepMetricsAccumulator()
        if rank == 0:
            count = 2**24 + 1
            value = torch.tensor(7.0)
            accumulator.add(ColdStartWindowLossOutput(value, count, value, count, value, count,
                count, torch.tensor(0.0), 0, torch.tensor(0.0), 0, torch.tensor(0.0), 0,
                {'g_rms': 2.0, 'empty_self_read_steps': 3}, {'g_rms': 4}))
        metrics = accumulator.compute()
        assert metrics['sup_target_count'] == 2**24 + 1
        assert metrics['bpb_w_utf8_bytes'] == 2**24 + 1
        assert metrics['total_loss_sum'] == 7
        assert metrics['diagnostics/g_rms'] == 2
        assert metrics['diagnostics/empty_self_read_steps'] == 3
        assert 'loss/self_vself_ce' not in metrics
        assert all(math.isfinite(value) for value in metrics.values())
    finally:
        dist.destroy_process_group()


def test_fp64_global_metrics_with_empty_rank(tmp_path, monkeypatch):
    if sys.platform == 'darwin':
        monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo0')
    mp.spawn(_distributed_metrics_worker, args=(str(tmp_path / 'metrics-store'),), nprocs=2, join=True)


def test_create_plan_forwards_manifest_core_exposure_groups(tiny_dataset, monkeypatch):
    import questra_training.trainer as module
    reader = DatasetReader(tiny_dataset)
    captured = {}
    def build(rows, **kwargs):
        captured.update(kwargs)
        return rows
    monkeypatch.setattr(module, 'build_update_plan', build)
    rows = module.create_update_plan(reader, make_autonomous_recipe())
    assert rows == reader.build_window_metas('train_autonomous', K=make_autonomous_recipe().num_candidates_k)
    assert captured['core_letter_exposures'] == reader.manifest['core_letter_audit']['window_ids']
    module.create_update_plan(reader, make_cold_start_recipe())
    assert captured['core_letter_exposures'] is None
