"""Both production Trainer stages consume only LPT-assigned windows on 1/2/4 CPU ranks."""
from datetime import timedelta
import hashlib
import json
from pathlib import Path
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tokenizers import Tokenizer, models

from questra_core.bundle import save_model_bundle
from questra_core.init_route_a import clone_with_open_gates
from questra_data.schemas import DOCUMENTS_SCHEMA, DEMONSTRATIONS_SCHEMA, write_parquet_table
from questra_training.param_groups import bundle_param_group_map
from questra_training.plan import assign_step_windows_lpt
from questra_training.recipe import make_cold_start_recipe, make_autonomous_recipe
from questra_training.trainer import Trainer
from test_model_and_init import make_model, remap_seq
from test_tr01_to_tr08 import _snapshot


def _write_fixture(root):
    tokenizer = root / 'tokenizer.json'
    Tokenizer(models.WordLevel({chr(97 + i): i for i in range(17)})).save(str(tokenizer))
    (root / 'dataset_manifest.json').write_text(json.dumps(dict(
        tokenizer=dict(plain_file=tokenizer.name), joint_calibration=dict(M_max=2, S_win_max=4))))
    model = clone_with_open_gates(make_model(num_hidden_layers=2))
    save_model_bundle(root / 'init', model, param_group_map=bundle_param_group_map(model),
                      base_metadata={}, init_metadata={}, tokenizer_plain_path=tokenizer)
    for stage in ('cold_start', 'autonomous'):
        split = 'train_' + stage
        rows, demos = [], []
        for i, total in enumerate((3, 5, 10)):
            wid = f'w{i}'
            units = []
            for j, ids in enumerate(([1 + i], list(range(2, total + 1)))):
                body = bytes(97 + token for token in ids)
                units.append(dict(unit_id=j, text_utf8=body, token_ids=ids,
                                  n_tokens=len(ids), utf8_bytes=len(body)))
            digest = hashlib.sha256(b''.join(u['text_utf8'] for u in units)).hexdigest()
            rows.append(dict(window_id=wid, document_id=wid, family_id=wid,
                doc_canonical_sha256=digest, doc_canonical_utf8_bytes=total,
                split=split, window_index=0, total_windows=1, is_doc_end=True,
                is_core_letter=False, primary_bucket=0, sub_bucket=None, language='en',
                n_units=len(units), n_world_tokens=total, utf8_bytes=total, units=units))
            inserts = [dict(after_unit_id=0, self_text_utf8=b'ef', self_token_ids=[4, 5],
                n_self_tokens=2, unsupervised_prefix_tokens=1, teacher_model='fixture',
                finish_reason='stop', screening_base_nll_sum=3., screening_cand_nll_sum=2.,
                screening_n_tokens=2)] if i == 2 else []
            demos.append(dict(window_id=wid, n_insertions=len(inserts), insertions=inserts,
                              total_self_tokens=2 * len(inserts)))
        write_parquet_table(rows, DOCUMENTS_SCHEMA, root / 'documents' / split / 'part.parquet', ['window_id'])
        if stage == 'cold_start':
            write_parquet_table(demos, DEMONSTRATIONS_SCHEMA,
                                root / 'demonstrations' / split / 'part.parquet', ['window_id'])


def _train(rank, world_size, root):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / f'store-{world_size}').as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    try:
        for stage, factory in [('cold_start', make_cold_start_recipe), ('autonomous', make_autonomous_recipe)]:
            dest = root / f'{stage}-{world_size}'
            recipe = factory(init_bundle_dir=str(root / 'init'), checkpoints_dir=str(dest / 'ckpt'),
                             bundles_dir=str(dest / 'bundles'), output_result_path=str(dest / 'result.json'),
                             target_batch_world_tokens=32, num_candidates_k=2, gradient_checkpointing=False)
            with Trainer(recipe, root, experiment_id='parity', device='cpu', backend='reference',
                         validate=False) as trainer:
                step, = trainer.plan.steps
                expected = assign_step_windows_lpt(step, trainer.meta_map, world_size)[rank]
                events, requests = {}, []
                if stage == 'cold_start':
                    load = trainer.reader.load_cold_start

                    def load_cold(window_ids):
                        ids = list(window_ids)
                        requests.append(ids)
                        for wid, seq in zip(ids, load(ids), strict=True):
                            events[wid] = seq.events
                            # Only the tiny model's special-token IDs differ from the corpus contract.
                            yield remap_seq(seq, trainer.model.config)

                    trainer.reader.load_cold_start = load_cold
                else:
                    load = trainer.reader.load_documents

                    def load_rows(split, window_ids):
                        ids = list(window_ids)
                        requests.append(ids)
                        rows = load(split, ids)
                        assert [r['window_id'] for r in rows] == ids
                        return rows

                    trainer.reader.load_documents = load_rows
                metrics = trainer.step()
                assert [sorted(ids) for ids in requests if ids] == ([sorted(expected)] if expected else [])
                if stage == 'autonomous':
                    for window in trainer.last_rollout.windows:
                        events[window.row['window_id']] = (
                            window.main_events, tuple((b.parent, b.rng, b.selected_idx, b.entered_self,
                                b.main, b.candidates) for b in window.boundaries), window.weight_version)
                assert sorted(events) == sorted(expected)
                assert trainer.completed_steps == trainer.scheduler.committed_steps == 1
                assert metrics['cum_world_tokens'] == step.cum_world_tokens_after == 18
                assert metrics['sup_target_count'] == step.sup_tokens
                local_targets = sum(trainer.meta_map[wid].n_sup_tokens for wid in expected)
                state = _snapshot(trainer)
                state.pop('metrics')  # timings are rank-local
                torch.save((state, events, local_targets), dest / f'rank-{rank}.pt')
    finally:
        dist.destroy_process_group()


def test_cold_and_autonomous_one_two_four_rank_parity(tmp_path, monkeypatch):
    monkeypatch.delenv('QUESTRA_EXPERIMENT_ID', raising=False)
    if sys.platform == 'darwin':
        monkeypatch.setenv('GLOO_SOCKET_IFNAME', 'lo0')
    _write_fixture(tmp_path)
    references = {}
    for world_size in (1, 2, 4):
        mp.spawn(_train, args=(world_size, tmp_path), nprocs=world_size)
        for stage in ('cold_start', 'autonomous'):
            events, target_counts = {}, []
            for rank in range(world_size):
                path = tmp_path / f'{stage}-{world_size}' / f'rank-{rank}.pt'
                state, local_events, targets = torch.load(path, weights_only=False)
                assert not events.keys() & local_events.keys()
                events.update(local_events)
                target_counts.append(targets)
                if world_size == 1:
                    references[stage] = state, events
                ref_state, ref_events = references[stage]
                for key in ('scheduler', 'completed_steps', 'steps', 'lrs'):
                    assert state[key] == ref_state[key]
                for key in ('weights', 'grads', 'moments'):
                    torch.testing.assert_close(state[key], ref_state[key], atol=2e-7, rtol=2e-5)
            assert events == ref_events and set(events) == {'w0', 'w1', 'w2'}
            if world_size > 1:
                assert len({n for n in target_counts if n}) > 1
            if world_size == 4:
                assert target_counts.count(0) == 1


def test_autonomous_recovery_replays_missing_versions_before_next_update(tmp_path, monkeypatch):
    from pathlib import Path
    import pytest
    from questra_core.bundle import load_model_bundle, model_state_sha256
    from questra_evaluation import periodic
    from questra_training.checkpointing import CheckpointIntegrityError, _verify_checkpoint

    monkeypatch.delenv("QUESTRA_EXPERIMENT_ID", raising=False)
    _write_fixture(tmp_path)
    work, remote = tmp_path / "run", tmp_path / "mirror"
    archive = work / "eval"
    options = dict(device="cpu", backend="reference", validate=False, experiment_id="recovery")

    def recipe(root, **kwargs):
        return make_autonomous_recipe(init_bundle_dir=str(tmp_path / "init"), checkpoints_dir=str(root / "ckpt"),
            bundles_dir=str(root / "bundles"), output_result_path=str(root / "result.json"),
            target_batch_world_tokens=1, num_candidates_k=2, gradient_checkpointing=False,
            checkpoint_every_world_tokens=1, keep_local_checkpoints=1, **kwargs)

    with Trainer(recipe(tmp_path / "baseline"), tmp_path, **options) as baseline:
        baseline.step()
        first = model_state_sha256(baseline.model)
        baseline.step()
        second = model_state_sha256(baseline.model)
        baseline.run()
        expected = _snapshot(baseline)
        expected.pop("metrics")
        events = baseline.last_rollout.windows
        final = model_state_sha256(baseline.model)

    def interrupted(model, reader, *, weight_version, **kwargs):
        if weight_version == "recovery/step-2":
            raise OSError("interrupted during evaluation")
        return dict(weight_version=weight_version, buckets={}, slices=[], probes=[])

    monkeypatch.setattr(periodic, "evaluate_reading", interrupted)
    with pytest.raises(OSError, match="interrupted during evaluation"):
        periodic.run_with_periodic_evaluation(recipe(work), tmp_path, evaluation_dir=archive,
            remote_mirror_dir=remote, **options)
    assert not (work / "result.json").exists()
    assert not (work / "bundles/step_000000000001").exists()
    assert not (work / "ckpt/step_000000000001").exists()
    saved = _verify_checkpoint(work / "ckpt/step_000000000002")
    assert saved["checkpoint_meta"]["budgets"] == dict(K=2, B_W=1, M_max=2, S_win_max=4)
    assert saved["data_state"] == {"next_step": 2}
    resume = recipe(work, init_mode="resume")
    with pytest.raises(CheckpointIntegrityError, match="numerics"):
        Trainer(resume, tmp_path, **(options | {"backend": "auto"}))
    with monkeypatch.context() as patch:
        original = Trainer._mount

        def different_budget(trainer, *args):
            original(trainer, *args)
            trainer.budgets["M_max"] += 1

        patch.setattr(Trainer, "_mount", different_budget)
        with pytest.raises(CheckpointIntegrityError, match="M_max"):
            Trainer(resume, tmp_path, **options)

    # One missing historical result after local rotation, one torn report at the restored cursor.
    (archive / "recovery%2Fstep-1.json").unlink()
    (archive / "recovery%2Fstep-2.json").write_text('{"weight_version":')
    calls = []
    def evaluate(model, reader, *, weight_version, **kwargs):
        calls.append((weight_version, model_state_sha256(model)))
        return dict(weight_version=weight_version, buckets={}, slices=[], probes=[])

    real_step = Trainer.step
    def checked_step(trainer):
        assert calls == [("recovery/step-1", first), ("recovery/step-2", second)]
        assert trainer.completed_steps == trainer.scheduler.committed_steps == 2
        assert trainer.scheduler.cum_world_tokens == saved["progress"]["cum_world_tokens"]
        metrics = real_step(trainer)
        assert trainer.last_rollout.windows == events
        actual = _snapshot(trainer)
        actual.pop("metrics")
        assert actual.pop("scheduler") == expected.pop("scheduler")
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        return metrics

    monkeypatch.setattr(periodic, "evaluate_reading", evaluate)
    monkeypatch.setattr(Trainer, "step", checked_step)
    result = periodic.run_with_periodic_evaluation(resume, tmp_path, evaluation_dir=archive,
        remote_mirror_dir=remote, **options)
    assert calls[-1] == ("recovery/step-3", final) and len(calls) == 3
    assert result["completed_steps"] == result["latest_remote_complete_step"] == 3
    assert result["cum_world_tokens"] == 18
    assert Path(result["local_bundles"][-1]).name == "#4"
    assert model_state_sha256(load_model_bundle(Path(result["remote_bundles"][-1]["uri"]).parent)[0]) == final
    assert {json.loads(p.read_text())["weight_version"] for p in archive.glob("*.json")} == {v for v, _ in calls}
    periodic.run_with_periodic_evaluation(resume, tmp_path, evaluation_dir=archive,
        remote_mirror_dir=remote, **options)
    assert len(calls) == 3


def test_resume_reconciles_unpublished_intermediate_milestone(tmp_path, monkeypatch):
    from questra_training.platform_adapter import PlatformAdapter

    monkeypatch.delenv("QUESTRA_EXPERIMENT_ID", raising=False)
    _write_fixture(tmp_path)
    work, remote = tmp_path / "run", tmp_path / "mirror"
    options = dict(device="cpu", backend="reference", validate=False, experiment_id="reconcile")
    recipe = make_autonomous_recipe(init_bundle_dir=str(tmp_path / "init"), checkpoints_dir=str(work / "ckpt"),
        bundles_dir=str(work / "bundles"), output_result_path=str(work / "result.json"),
        target_batch_world_tokens=1, num_candidates_k=2, gradient_checkpointing=False,
        checkpoint_every_world_tokens=1, keep_local_checkpoints=4)

    # Crash right after writing step-1 milestone checkpoint, before submitting it or publishing its bundle.
    with monkeypatch.context() as patch:
        def crash_before_submit(self, ckpt_dir, *, wait=False):
            raise OSError("crash before milestone upload")
        patch.setattr(PlatformAdapter, "submit_checkpoint", crash_before_submit)
        with pytest.raises(OSError, match="crash before milestone upload"):
            Trainer(recipe, tmp_path, remote_mirror_dir=remote, **options).run()

    assert (work / "ckpt/step_000000000001/manifest.json").is_file()
    assert not (work / "bundles").exists() or not any((work / "bundles").iterdir())
    resume = make_autonomous_recipe(init_mode="resume", init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(work / "ckpt"), bundles_dir=str(work / "bundles"),
        output_result_path=str(work / "result.json"), target_batch_world_tokens=1, num_candidates_k=2,
        gradient_checkpointing=False, checkpoint_every_world_tokens=1, keep_local_checkpoints=4)
    with Trainer(resume, tmp_path, remote_mirror_dir=remote, **options) as trainer:
        result = trainer.run()
    assert result["completed_steps"] == 3
    uploaded_steps = {entry["step"] for entry in result["remote_checkpoints"]}
    assert {1, 2, 3} <= uploaded_steps
    bundle_versions = {
        json.loads((Path(entry["uri"]).parent / "init_metadata.json").read_text())["weight_version"]
        for entry in result["remote_bundles"]
    }
    assert {"reconcile/step-1", "reconcile/step-2", "reconcile/step-3"} <= bundle_versions


def _rank_zero_callback_worker(rank, world_size, fixture_dir, work_dir):
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=(root / 'store').as_uri(),
                            rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    try:
        recipe = make_autonomous_recipe(init_bundle_dir=str(Path(fixture_dir) / "init"),
            checkpoints_dir=str(root / "ckpt"), bundles_dir=str(root / "bundles"),
            output_result_path=str(root / "result.json"), target_batch_world_tokens=1, num_candidates_k=2,
            gradient_checkpointing=False, checkpoint_every_world_tokens=1, max_steps=1)
        seen = []
        callback = (lambda model, version: seen.append(version)) if rank == 0 else None
        with Trainer(recipe, fixture_dir, device="cpu", backend="reference", validate=False,
                     experiment_id="cb-lockstep", on_snapshot=callback) as trainer:
            trainer.run()
        if rank == 0:
            (root / "seen.json").write_text(json.dumps(seen))
    finally:
        dist.destroy_process_group()


def test_rank_zero_only_on_snapshot_keeps_collective_lockstep(tmp_path):
    _write_fixture(tmp_path)
    work = tmp_path / "cb"
    work.mkdir()
    mp.spawn(_rank_zero_callback_worker, args=(2, str(tmp_path), str(work)), nprocs=2, join=True)
    assert json.loads((work / "seen.json").read_text()) == ["cb-lockstep/step-1"]


def test_eval_cli_train_runs_periodic_evaluation(tmp_path, monkeypatch):
    from questra_evaluation import cli as eval_cli, periodic
    from questra_training import dataset as dataset_module

    monkeypatch.delenv("QUESTRA_EXPERIMENT_ID", raising=False)
    _write_fixture(tmp_path)
    work, archive = tmp_path / "cli_run", tmp_path / "cli_eval"
    recipe = make_autonomous_recipe(init_bundle_dir=str(tmp_path / "init"), checkpoints_dir=str(work / "ckpt"),
        bundles_dir=str(work / "bundles"), output_result_path=str(work / "result.json"),
        target_batch_world_tokens=1, num_candidates_k=2, gradient_checkpointing=False,
        checkpoint_every_world_tokens=1, max_steps=1)
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(recipe.to_json())
    from types import SimpleNamespace
    monkeypatch.setattr(dataset_module, "validate_dataset", lambda *a, **kw: SimpleNamespace(ok=True))
    monkeypatch.setattr(periodic, "evaluate_reading",
        lambda model, reader, *, weight_version, **kw: dict(weight_version=weight_version, buckets={}, slices=[], probes=[]))
    rc = eval_cli.main(["train", "--recipe", str(recipe_path), "--dataset-dir", str(tmp_path),
                        "--evaluation-dir", str(archive), "--experiment-id", "cli-exp",
                        "--device", "cpu", "--backend", "reference"])
    assert rc == 0
    saved = list(archive.glob("*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text())["weight_version"] == "cli-exp/step-1"


def test_resume_publication_identity_destination_and_remote_only_target(tmp_path, monkeypatch):
    import shutil

    monkeypatch.delenv("QUESTRA_EXPERIMENT_ID", raising=False)
    _write_fixture(tmp_path)
    shared_bundles = tmp_path / "shared_bundles"
    mirror_a, mirror_b = tmp_path / "mirror_a", tmp_path / "mirror_b"
    base_opts = dict(device="cpu", backend="reference", validate=False)

    # Experiment A exports step 1 into shared_bundles and mirror_a.
    work_a = tmp_path / "exp_a"
    recipe_a = make_autonomous_recipe(init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(work_a / "ckpt"), bundles_dir=str(shared_bundles),
        output_result_path=str(work_a / "result.json"), target_batch_world_tokens=1,
        num_candidates_k=2, gradient_checkpointing=False, checkpoint_every_world_tokens=1,
        max_steps=1, keep_local_checkpoints=4)
    with Trainer(recipe_a, tmp_path, remote_mirror_dir=mirror_a, experiment_id="exp-a", **base_opts) as ta:
        res_a = ta.run()
    assert res_a["completed_steps"] == 1 and len(res_a["remote_bundles"]) == 1

    # 1. Resuming exp-a against a DIFFERENT empty mirror_b must NOT trust mirror_a's receipts.
    resume_a = make_autonomous_recipe(init_mode="resume", init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(work_a / "ckpt"), bundles_dir=str(shared_bundles),
        output_result_path=str(work_a / "result.json"), target_batch_world_tokens=1,
        num_candidates_k=2, gradient_checkpointing=False, checkpoint_every_world_tokens=1,
        max_steps=1, keep_local_checkpoints=4)
    with Trainer(resume_a, tmp_path, remote_mirror_dir=mirror_b, experiment_id="exp-a", **base_opts) as tb:
        res_b = tb.run()
    assert any(e["step"] == 1 for e in res_b["remote_checkpoints"])
    assert len(res_b["remote_bundles"]) == 1
    assert Path(res_b["remote_bundles"][0]["uri"]).is_relative_to(mirror_b.resolve())

    # 2. Remote-only resume already at target (empty local ckpt & bundles) must still report local step + remote bundle.
    fresh_work = tmp_path / "fresh_remote_only"
    resume_remote = make_autonomous_recipe(init_mode="resume", init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(fresh_work / "ckpt"), bundles_dir=str(fresh_work / "bundles"),
        output_result_path=str(fresh_work / "result.json"), target_batch_world_tokens=1,
        num_candidates_k=2, gradient_checkpointing=False, checkpoint_every_world_tokens=1,
        max_steps=1, keep_local_checkpoints=4)
    with Trainer(resume_remote, tmp_path, remote_mirror_dir=mirror_a, experiment_id="exp-a", **base_opts) as tr:
        res_r = tr.run()
    assert res_r["latest_local_complete_step"] == 1
    assert res_r["latest_remote_complete_step"] == 1
    assert len(res_r["remote_bundles"]) == 1

    # 3. Different experiment sharing shared_bundles must NOT reuse exp-a's bundle for step 1.
    work_c = tmp_path / "exp_c"
    mirror_c = tmp_path / "mirror_c"
    recipe_c = make_autonomous_recipe(init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(work_c / "ckpt"), bundles_dir=str(shared_bundles),
        output_result_path=str(work_c / "result.json"), target_batch_world_tokens=1,
        num_candidates_k=2, gradient_checkpointing=False, checkpoint_every_world_tokens=1,
        max_steps=1, keep_local_checkpoints=4)
    with Trainer(recipe_c, tmp_path, remote_mirror_dir=mirror_c, experiment_id="exp-c", **base_opts) as tc0:
        tc0.step()
        tc0.snapshot_steps.add(1)
        tc0._save()
    resume_c = make_autonomous_recipe(init_mode="resume", init_bundle_dir=str(tmp_path / "init"),
        checkpoints_dir=str(work_c / "ckpt"), bundles_dir=str(shared_bundles),
        output_result_path=str(work_c / "result.json"), target_batch_world_tokens=1,
        num_candidates_k=2, gradient_checkpointing=False, checkpoint_every_world_tokens=1,
        max_steps=1, keep_local_checkpoints=4)
    with Trainer(resume_c, tmp_path, remote_mirror_dir=mirror_c, experiment_id="exp-c", **base_opts) as tc:
        res_c = tc.run()
    versions_c = [json.loads((Path(e["uri"]).parent / "init_metadata.json").read_text())["weight_version"]
                  for e in res_c["remote_bundles"]]
    assert versions_c == ["exp-c/step-1"]
