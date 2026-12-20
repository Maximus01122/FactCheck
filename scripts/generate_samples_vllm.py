#!/usr/bin/env python
"""Sample n judge answers per example through the vLLM server (data for SFT / DPO / GRPO).

Typical use (supervisor plan): 100 examples from each of the four datasets, 8 samples each.
  .venv/bin/python scripts/generate_samples_vllm.py --config configs/ragtruth_binary_vllm.yaml \
      --split train --per-dataset 100 --n 8 --condition M0 --out artifacts/samples/train_m0_n8.jsonl

Examples are drawn per dataset with a fixed seed (sorted ids, then shuffled), so reruns are identical.
Output: one JSON line per example with gold, the prompt hash and the n completions (raw text, parsed label or
error, token counts, `correct`). Nothing here uses gold in the prompt; gold only labels the samples afterwards.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factcheck.config import load_config  # noqa: E402
from factcheck.data import load_examples  # noqa: E402
from factcheck.io import digest  # noqa: E402
from factcheck.prompts import BinaryJudgment, parse_judgment, prompt_messages  # noqa: E402
from factcheck.resources import resolve_models, resolved_spec  # noqa: E402
from factcheck.schema import Judgment  # noqa: E402
from factcheck.verifiers.base import load_features  # noqa: E402
from factcheck.vllm_client import VLLMJudge  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/ragtruth_binary_vllm.yaml")
    p.add_argument("--split", default="train")
    p.add_argument("--condition", default="M0")
    p.add_argument("--datasets", nargs="+", help="Example.dataset names (default: all in the split)")
    p.add_argument("--per-dataset", type=int, default=100)
    p.add_argument("--n", type=int, default=8, help="samples per example")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--features", help="features jsonl (needed for conditions that use verifier signals)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    config = load_config(args.config)
    examples = load_examples(config, args.split)
    if args.datasets:
        examples = [e for e in examples if e.dataset in set(args.datasets)]
    by_dataset = defaultdict(list)
    for e in sorted(examples, key=lambda e: e.id):
        by_dataset[e.dataset].append(e)
    chosen = []
    for name, rows in sorted(by_dataset.items()):
        random.Random(f"{args.seed}:{name}").shuffle(rows)
        chosen += rows[: args.per_dataset]
        print(f"{name}: {min(len(rows), args.per_dataset)} of {len(rows)}", flush=True)

    lock = resolve_models(config)
    spec = resolved_spec(config, lock, "judge")
    signals = config.conditions[args.condition]
    features = {e.id: {} for e in chosen}
    if signals:
        features, _ = load_features(config, args.split, chosen, lock, signals, args.features)
    binary = config.label_mode == "binary_supported"
    schema = (BinaryJudgment if binary else Judgment).model_json_schema()
    judge = VLLMJudge(spec, config.inference, schema)
    template = config.prompt_path(args.condition).read_text()
    prompts = [
        prompt_messages(
            template, e, {s: features[e.id][s] for s in signals}, config.prompt_signal_scales,
            config.prompt_score_normalization,
        )
        for e in chosen
    ]
    results = judge.sample_many(prompts, args.n, args.temperature, args.top_p, args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    correct = total = 0
    with out.open("w") as stream:
        for e, messages, result in zip(chosen, prompts, results):
            samples = []
            if isinstance(result, Exception):
                samples = [{"error": f"{type(result).__name__}: {result}"}]
            else:
                for r in result:
                    sample = {"raw": r["text"], "input_tokens": r["input_tokens"], "truncated": r["truncated"]}
                    try:
                        if r["truncated"]:
                            raise ValueError("truncated")
                        label = parse_judgment(r["text"], {x.id for x in e.evidence}, config.label_mode).label
                        sample.update(label=label, correct=label == e.gold.label)
                    except Exception as exc:
                        sample.update(label=None, correct=False, error=f"{type(exc).__name__}: {exc}")
                    samples.append(sample)
            total += len(samples)
            correct += sum(s.get("correct", False) for s in samples)
            stream.write(
                json.dumps(
                    {
                        "example_id": e.id,
                        "dataset": e.dataset,
                        "split": e.split.value,
                        "condition": args.condition,
                        "gold": e.gold.label,
                        "prompt_hash": digest(messages),
                        "n": args.n,
                        "temperature": args.temperature,
                        "samples": samples,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"wrote {out}: {len(chosen)} examples, {total} samples, {correct / max(total, 1):.3f} correct")


if __name__ == "__main__":
    main()
