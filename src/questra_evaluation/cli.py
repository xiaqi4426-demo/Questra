"""Command-line C02 acceptance and evaluation-attached training runner."""
import argparse
import json
import os
import sys
from .c02_checks import run_c02_suite


def main(argv=None):
    parser=argparse.ArgumentParser(prog="questra-eval",description="Questra evaluation and C02 acceptance")
    subs=parser.add_subparsers(dest="command",required=True)
    verify=subs.add_parser("verify-c02",help="Run the seven C02 acceptance suites")
    verify.add_argument("--mode",choices=("local-smoke","full-base"),default="local-smoke")
    verify.add_argument("--base-dir")
    verify.add_argument("--c01-lock",dest="c01_lock_path")
    verify.add_argument("--tokenizer-plain",dest="tokenizer_plain_path")
    verify.add_argument("--golden-fixtures-dir")
    verify.add_argument("--output-report",dest="output_report_path",default="c02_report.json")
    verify.add_argument("--output-bundle",dest="output_bundle_dir")
    verify.add_argument("--allow-cpu-dry-run",action="store_true",
                        help="Allow an unverified CPU full-base rehearsal; never certifies starting point #2")
    verify.add_argument("--seed",type=int,default=20261205)
    train=subs.add_parser("train",help="Run training with read-only periodic milestone evaluation")
    train.add_argument("--recipe",help="recipe JSON file or inline JSON; defaults to QUESTRA_CONFIG")
    train.add_argument("--dataset-dir")
    train.add_argument("--c01-lock")
    train.add_argument("--evaluation-dir",required=True,help="directory for periodic milestone evaluation JSON reports")
    train.add_argument("--experiment-id")
    train.add_argument("--remote-mirror-dir")
    train.add_argument("--device")
    train.add_argument("--backend",choices=("auto","reference","fast"))
    train.add_argument("--distributed-backend",choices=("gloo","nccl"))
    args=vars(parser.parse_args(argv)); command=args.pop("command")
    if command == "train":
        from questra_training.cli import _configuration, wait_for_primary_exit
        from questra_training.distributed import DistributedStepAbortError, NonFiniteGradientError
        from questra_training.platform_adapter import is_nonfinite_metric_error
        from questra_training.trainer import TrainingInterrupted
        from .periodic import run_with_periodic_evaluation

        initial_ppid = os.getppid()
        evaluation_dir = args.pop("evaluation_dir")
        ns = argparse.Namespace(**args)
        try:
            recipe, options = _configuration(ns)
            dataset_dir = options.pop("dataset_dir")
            result = run_with_periodic_evaluation(
                recipe, dataset_dir, evaluation_dir=evaluation_dir,
                **{k: v for k, v in options.items() if v is not None})
            if int(os.environ.get("RANK", "0")) == 0:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return 0
        except TrainingInterrupted as exc:
            print(str(exc), file=sys.stderr)
            return exc.exit_code
        except (ValueError, OSError, RuntimeError) as exc:
            if is_nonfinite_metric_error(exc):
                raise
            if (isinstance(exc, DistributedStepAbortError) and not isinstance(exc, NonFiniteGradientError)
                    and int(os.environ.get("RANK", "0")) != 0 and os.environ.get("TORCHELASTIC_RUN_ID")):
                wait_for_primary_exit(initial_ppid)
            print(f"questra-eval: {exc}", file=sys.stderr)
            return 1
    report=run_c02_suite(**args)
    print("ID               Status           Check")
    for check in report["checks"]:
        print(f"{check['id']:<16} {check['status']:<16} {check['name']}")
        if not check["passed"]:
            for detail in check["details"]:
                if isinstance(detail,str): print(f"  {detail.splitlines()[0]}")
        for detail in check["details"]:
            if isinstance(detail,dict) and "status" in detail:
                print(f"  {detail['id']:<14} {detail['status']}")
    print("C02 PASS" if report["passed"] else "C02 FAIL")
    print(f"JSON report: {args['output_report_path']}")
    return 0 if report["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
