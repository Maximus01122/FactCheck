from __future__ import annotations

import argparse
import importlib.util
import json
import sys

from .config import load_config
from .data import load_examples, prepare
from .io import write_json
from .resources import resolve_models


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evidence-conditioned judge research pipeline")
    parser.add_argument("--config", default="configs/base.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Validate, group and persist train/held-out datasets")
    lock = sub.add_parser("lock-models", help="Resolve Hugging Face model revisions")
    lock.add_argument("--refresh", action="store_true")
    sub.add_parser("doctor", help="Inspect configured modules and worker executables; no weights are loaded")
    pilot = sub.add_parser(
        "pilot", help="Run judge only, then all signals, then judge with signals on the same sample"
    )
    pilot.add_argument("--resume-run")
    pilot.add_argument("--stop-after", choices=["judge_only"])
    pilot.add_argument("--use-signal-parts", action="store_true")
    pilot.add_argument("--run-receipt", help="Persist parent run path immediately for dependent jobs")
    parts = sub.add_parser("pilot-score", help="Compute checkpointed verifier shards after J0")
    parts.add_argument("--run", required=True)
    parts.add_argument("--verifiers", nargs="+", required=True)
    parts.add_argument("--shard-index", type=int, default=0)
    parts.add_argument("--num-shards", type=int, default=1)
    conflicts = sub.add_parser("analyze-conflicts", help="Reanalyse a completed pilot; no model inference")
    conflicts.add_argument("--run", required=True, help="Parent pilot run directory")
    for name in ("score", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument(
            "--split",
            required=True,
            choices=["train", "validation", "development", "pilot_evaluation", "external_transfer", "test"],
        )
        p.add_argument("--conditions", nargs="+", help="Condition names from the configuration")
        if name == "evaluate":
            p.add_argument("--resume-run")
    train = sub.add_parser("train", help="Train SFT/DPO according to the configuration")
    train.add_argument("--resume-run")
    comparison = sub.add_parser("compare")
    comparison.add_argument("--left", required=True, help="predictions.jsonl")
    comparison.add_argument("--right", required=True, help="predictions.jsonl")
    comparison.add_argument("--left-condition", required=True)
    comparison.add_argument("--right-condition", required=True)
    comparison.add_argument("--dataset", required=True)
    comparison.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "prepare":
        result = prepare(config)
    elif args.command == "lock-models":
        result = resolve_models(config, args.refresh)
    elif args.command == "doctor":
        import shutil

        result = {
            "python": sys.version,
            "judge": config.judge.model_dump(mode="json"),
            "modules": {
                p: importlib.util.find_spec(p) is not None
                for p in ("torch", "transformers", "peft", "datasets", "spacy")
            },
        }
        workers = {}
        for name, spec in config.verifiers.items():
            if "command" in spec.options:
                executable = spec.options["command"][0]
                path = config.path(executable)
                workers[name] = {
                    "executable_found": path.is_file() or shutil.which(executable) is not None,
                    "command": spec.options["command"],
                }
        result["workers"] = workers
    elif args.command == "train":
        from .training import train

        result = {"run": str(train(config, args.resume_run))}
    elif args.command == "pilot":
        from .pilot import run_pilot

        callback = (
            (lambda path: write_json(config.path(args.run_receipt), {"pilot_run": str(path)}))
            if args.run_receipt
            else None
        )
        result = {
            "pilot_run": str(
                run_pilot(
                    config,
                    args.resume_run,
                    stop_after=args.stop_after,
                    use_signal_parts=args.use_signal_parts,
                    on_run_created=callback,
                )
            )
        }
    elif args.command == "pilot-score":
        from .pilot_parts import score_pilot_parts

        result = {
            "parts": score_pilot_parts(
                config,
                args.run,
                args.verifiers,
                args.shard_index,
                args.num_shards,
            )
        }
    elif args.command == "analyze-conflicts":
        from .conflicts import analyze_pilot_run

        result = {"conflict_analysis": str(analyze_pilot_run(config, args.run))}
    elif args.command == "evaluate":
        from .evaluation import evaluate

        result = {"run": str(evaluate(config, args.split, args.conditions, args.resume_run))}
    elif args.command == "score":
        from .evaluation import condition_names
        from .verifiers.base import save_features, score_examples

        if args.split == "test" and config.evaluation.get("phase") != "final":
            raise ValueError("Test signals are reserved for evaluation.phase: final")
        examples = load_examples(config, args.split)
        lock = resolve_models(config)
        names = sorted({v for c in condition_names(config, args.conditions) for v in config.conditions[c]})
        signals, identities = score_examples(config, examples, lock, names)
        result = {"features": str(save_features(config, args.split, examples, signals, identities))}
    else:
        from .metrics import load_predictions, paired_compare

        result = paired_compare(
            load_predictions(args.left, args.left_condition, args.dataset),
            load_predictions(args.right, args.right_condition, args.dataset),
            config.bootstrap_samples,
            config.seed,
        )
        write_json(config.path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
