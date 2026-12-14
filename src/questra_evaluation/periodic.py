"""Read the fixed development split at autonomous bundle milestones."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from urllib.parse import quote

import torch

from questra_core.bundle import load_model_bundle
from questra_core.protocol import world_byte_counts
from questra_sampling import RolloutPolicy, rollout, unit_ids
from questra_training.platform_adapter import _atomic_json
from questra_training.trainer import Trainer


@torch.no_grad()
def evaluate_reading(model, reader, *, weight_version, seed, backend="auto"):
    rows = reader.load_documents("val_dev", reader.documents("val_dev"))
    probes = json.loads((reader.dataset_dir / "val_probe_ids.json").read_text())
    selected = set(probes["checkpoint_slice_window_ids"])
    slices = frozenset((row["window_id"], i) for row in rows if row["window_id"] in selected
                       for i in range(len(row["units"]) - 1))
    policy = RolloutPolicy(weight_version, 1, reader.m_max, reader.s_win_max, seed,
                           phase="evaluation", backend=backend, slices=slices)
    windows = rollout(model, rows, "main_only", policy).windows
    buckets = defaultdict(Counter)
    comparisons, texts = [], []
    for w in windows:
        wid = w.row["window_id"]
        bucket = w.row["primary_bucket"]
        totals = buckets[bucket]
        count = world_byte_counts(w.row["units"])[1]
        totals["bytes"] += count
        totals["non_eos_nll"] += w.initial_nll + math.fsum(b.main_nll for b in w.boundaries) - w.main_eos_nll
        totals["boundaries"] += len(w.boundaries)
        totals["eligible"] += sum(b.can_add_self for b in w.boundaries)
        entries = []
        for i, b in enumerate(w.boundaries):
            if not b.entered_self:
                continue
            totals["entries"] += 1
            totals["self_tokens"] += len(b.main.content)
            if b.disabled_nll is not None:
                n = len(unit_ids(w.row["units"][i + 1])) + int(
                    w.row["is_doc_end"] and i + 1 == len(w.boundaries))
                comparisons.append(dict(window_id=wid, cut=i, target_count=n, enabled_nll=b.main_nll,
                    disabled_nll=b.disabled_nll, gain=(b.disabled_nll - b.main_nll) / n))
            if wid in probes["human_read_window_ids"]:
                entries.append(dict(cut=i, exit_kind=b.main.exit_kind,
                    text=reader.tokenizer.decode(list(b.main.content), skip_special_tokens=False)))
        if wid in probes["human_read_window_ids"]:
            texts.append(dict(window_id=wid, bucket=bucket, entries=entries))

    readings = {}
    for bucket, totals in sorted(buckets.items()):
        readings[bucket] = dict(totals, entries=totals["entries"], self_tokens=totals["self_tokens"],
            bpb_w=totals["non_eos_nll"] / (math.log(2) * totals["bytes"]) if totals["bytes"] else None,
            entry_rate=totals["entries"] / totals["eligible"] if totals["eligible"] else None)
    return dict(weight_version=weight_version, buckets=readings, slices=comparisons, probes=texts)


def _archived_model(trainer, step, version):
    for directory in Path(trainer.recipe.bundles_dir).glob(f"step_{step:012d}*"):
        metadata = json.loads((directory / "init_metadata.json").read_text())
        if metadata.get("weight_version") == version and metadata["plan_sha256"] == trainer.plan.plan_sha256:
            return load_model_bundle(directory)[0]
    # Older NVMe snapshots may have rotated out. Fetch only the model payload.
    return trainer.platform.checkpoint_model(step, trainer.experiment_id, trainer.plan.plan_sha256)


def run_with_periodic_evaluation(recipe, dataset_dir, *, evaluation_dir, **options):
    """Attach read-only evaluation at the upper layer. Trainer owns the update clock."""
    with Trainer(recipe, dataset_dir, **options) as trainer:
        directory = Path(evaluation_dir)

        def evaluate(model, version, *, step=None):
            path = directory / f"{quote(version, safe='')}.json"
            try:
                saved = json.loads(path.read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                saved = None
            if (isinstance(saved, dict) and saved.get("complete") is True
                    and saved.get("weight_version") == version
                    and saved.get("plan_sha256") == trainer.plan.plan_sha256
                    and {"buckets", "slices", "probes"} <= saved.keys()):
                return
            if step is not None and step != trainer.completed_steps:
                model = _archived_model(trainer, step, version).to(trainer.device)
            report = evaluate_reading(model, trainer.reader, weight_version=version,
                                      seed=trainer.recipe.run_seed, backend=trainer.backend)
            directory.mkdir(parents=True, exist_ok=True)
            _atomic_json(path, dict(report, complete=True, plan_sha256=trainer.plan.plan_sha256))

        trainer.on_snapshot = evaluate
        if trainer.start_mode == "resume" and trainer.recipe.stage == "autonomous":
            for step in sorted(trainer.snapshot_steps):
                trainer._writer(lambda step=step: evaluate(
                    trainer.model, f"{trainer.experiment_id}/step-{step}", step=step))
        return trainer.run()
