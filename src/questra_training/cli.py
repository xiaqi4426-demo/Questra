"""One CLI for standalone and coordinator-launched offline training."""
import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
import sys
import signal
import time

from .calibrator import calibrate_b_to_self
from .checkpointing import _verify_checkpoint
from .dataset import DatasetReader
from .distributed import DistributedStepAbortError, NonFiniteGradientError
from .platform_adapter import is_nonfinite_metric_error
from .recipe import TrainingRecipe, recipe_json_schema
from .trainer import TrainingInterrupted, create_update_plan, run_training


def _configuration(args):
    raw = args.recipe or os.environ.get('QUESTRA_CONFIG')
    if raw is None:
        raise ValueError('--recipe or QUESTRA_CONFIG is required')
    text = str(raw)
    data = json.loads(text if text.lstrip().startswith('{') else Path(text).read_text())
    # The coordinator may wrap the recipe together with dataset/runtime inputs.
    runtime_keys = {'dataset_dir', 'experiment_id', 'c01_lock', 'c01_lock_path', 'remote_mirror_dir',
                    'device', 'backend', 'distributed_backend'}
    if 'recipe' in data:
        if set(data) - runtime_keys - {'recipe'}:
            raise ValueError('unknown coordinator configuration field')
        recipe_data = data['recipe']
        recipe = (TrainingRecipe.from_dict(recipe_data) if isinstance(recipe_data, dict)
                  else TrainingRecipe.from_json(recipe_data))
    else:
        known = {f.name for f in fields(TrainingRecipe)}
        if set(data) - known - runtime_keys:
            raise ValueError('unknown training configuration field')
        recipe = TrainingRecipe.from_dict({k: v for k, v in data.items() if k in known})
    options = {}
    for key in runtime_keys - {'c01_lock_path'}:
        value = getattr(args, key, None)
        if value is None:
            value = data.get(key, data.get('c01_lock_path') if key == 'c01_lock' else None)
        options['c01_lock_path' if key == 'c01_lock' else key] = value
    if not options['dataset_dir']:
        raise ValueError('--dataset-dir or dataset_dir in QUESTRA_CONFIG is required')
    return recipe, options


def _parser():
    parser = argparse.ArgumentParser(prog='questra-train')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'plan'):
        p = sub.add_parser(name)
        p.add_argument('--recipe', help='recipe JSON file or inline JSON; defaults to QUESTRA_CONFIG')
        p.add_argument('--dataset-dir')
        p.add_argument('--c01-lock')
        if name == 'run':
            p.add_argument('--experiment-id')
            p.add_argument('--remote-mirror-dir')
            p.add_argument('--device')
            p.add_argument('--backend', choices=('auto', 'reference', 'fast'))
            p.add_argument('--distributed-backend', choices=('gloo', 'nccl'))
        else:
            p.add_argument('--output', required=True)
    p = sub.add_parser('calibrate-bias')
    p.add_argument('--bundle-2-5', required=True)
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--output-bundle-3', required=True)
    p.add_argument('--m-max', type=int, required=True)
    p.add_argument('--s-win-max', type=int, required=True)
    p.add_argument('--target-p0', type=float, default=.20)
    p.add_argument('--seed', type=int, default=20261206)
    p.add_argument('--c01-lock')
    p.add_argument('--report-path')
    p.add_argument('--device')
    p = sub.add_parser('verify-checkpoint')
    p.add_argument('checkpoint_dir')
    sub.add_parser('schema')
    return parser


def wait_for_primary_exit(initial_ppid, exit_marker=None):
    """Keep peers alive while rank zero reports; SIGTERM still runs atexit."""
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    deadline = time.monotonic() + float(os.environ.get('QUESTRA_ABORT_GRACE_SECONDS', '300.0'))
    while time.monotonic() < deadline:
        if (exit_marker is not None and exit_marker.exists()) or os.getppid() != initial_ppid:
            return
        time.sleep(0.02)


def main(argv=None):
    initial_ppid = os.getppid()
    args = _parser().parse_args(argv)
    try:
        if args.command == 'schema':
            result = recipe_json_schema()
        elif args.command == 'verify-checkpoint':
            data = _verify_checkpoint(args.checkpoint_dir)
            result = dict(checkpoint_meta=data['checkpoint_meta'], progress=data['progress'],
                          scheduler=data['scheduler'], plan_sha256=data['update_plan']['plan_sha256'])
        elif args.command == 'calibrate-bias':
            result = calibrate_b_to_self(args.bundle_2_5, args.dataset_dir, args.output_bundle_3,
                m_max=args.m_max, s_win_max=args.s_win_max, target_p0=args.target_p0, seed=args.seed,
                c01_lock_path=args.c01_lock, report_path=args.report_path, device=args.device)
        else:
            recipe, options = _configuration(args)
            dataset_dir = options.pop('dataset_dir')
            if args.command == 'plan':
                reader = DatasetReader(dataset_dir, c01_lock_path=options['c01_lock_path'])
                plan = create_update_plan(reader, recipe)
                plan.to_json(args.output)
                result = dict(plan_sha256=plan.plan_sha256, total_steps=plan.total_steps,
                              total_windows=plan.total_windows, total_world_tokens=plan.total_world_tokens,
                              total_sup_tokens=plan.total_sup_tokens, summary_stats=plan.summary_stats)
            else:
                result = run_training(recipe, dataset_dir, **{k: v for k, v in options.items() if v is not None})
        if int(os.environ.get('RANK', '0')) == 0:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
        return 0
    except TrainingInterrupted as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except (ValueError, OSError, RuntimeError) as exc:
        if is_nonfinite_metric_error(exc):
            raise
        if (isinstance(exc, DistributedStepAbortError) and not isinstance(exc, NonFiniteGradientError)
                and int(os.environ.get('RANK', '0')) != 0 and os.environ.get('TORCHELASTIC_RUN_ID')):
            wait_for_primary_exit(initial_ppid)
        print(f'questra-train: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
