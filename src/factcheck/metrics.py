from __future__ import annotations

from collections import defaultdict
from statistics import mean

import numpy as np

from .io import digest, read_jsonl
from .schema import LABELS


def normalization_report(rows):
    groups = defaultdict(list)
    for row in rows:
        for name, detail in row.get("metadata", {}).get("prompt_score_normalization", {}).items():
            groups[name].append(detail)
    result = {}
    for name, items in groups.items():
        available = [x for x in items if x["raw_score"] is not None]
        clipped = sum(x["clipped"] for x in available)
        result[name] = {
            "available_scores": len(available),
            "missing_scores": len(items) - len(available),
            "clipped_scores": clipped,
            "clipped_fraction": clipped / len(available) if available else None,
            "raw_minimum": min(x["raw_score"] for x in available) if available else None,
            "raw_maximum": max(x["raw_score"] for x in available) if available else None,
        }
    return result


def metrics(rows, labels=LABELS):
    """Invalid outputs remain errors in all primary denominators, never silently dropped."""
    if not rows:
        return {"n": 0}
    gold = [r["gold"]["label"] for r in rows]
    pred = [r["prediction"]["label"] if r["status"] == "ok" and r.get("prediction") else None for r in rows]
    recalls, f1s, per_class = [], [], {}
    for label in labels:
        tp = sum(g == p == label for g, p in zip(gold, pred))
        fp = sum(g != label and p == label for g, p in zip(gold, pred))
        fn = sum(g == label and p != label for g, p in zip(gold, pred))
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        recalls.append(recall)
        f1s.append(f1)
        per_class[label] = {
            "reference_count": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": recall,
            "f1": f1,
        }
    errors = sum(g != "SUPPORTS" for g in gold)
    valid = [g == p for g, p in zip(gold, pred) if p is not None]
    confusion = {g: {p: 0 for p in (*labels, "INVALID")} for g in labels}
    for g, p in zip(gold, pred):
        confusion[g][p or "INVALID"] += 1
    return {
        "n": len(rows),
        "valid_outputs": sum(p is not None for p in pred),
        "coverage": sum(p is not None for p in pred) / len(rows),
        "json_valid_rate": mean(bool(r.get("json_valid", False)) for r in rows),
        "schema_valid_rate": mean(bool(r.get("schema_valid", False)) for r in rows),
        "accuracy_on_valid_outputs": mean(valid) if valid else None,
        "accuracy": mean(g == p for g, p in zip(gold, pred)),
        "macro_f1": mean(f1s),
        "balanced_accuracy": mean(x for x in recalls if x is not None),
        "false_accept_rate": sum(g != "SUPPORTS" and p == "SUPPORTS" for g, p in zip(gold, pred)) / errors
        if errors
        else None,
        "error_reference_count": errors,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "mean_judge_seconds": mean(r.get("elapsed_seconds", 0.0) for r in rows),
        "signal_errors": sum(s["status"] == "error" for r in rows for s in r.get("signals", {}).values()),
        "signal_missing": sum(s["status"] == "missing" for r in rows for s in r.get("signals", {}).values()),
        "prompt_score_normalization": normalization_report(rows),
    }


def report(rows):
    grouped = defaultdict(list)
    lengths = defaultdict(list)
    for r in rows:
        grouped[(r["condition"], r["dataset"])].append(r)
        words = r.get("metadata", {}).get("claim_words")
        if words is not None:
            lengths[
                (
                    r["condition"],
                    r["dataset"],
                    "<20" if words < 20 else "20-39" if words < 40 else ">=40",
                )
            ].append(r)
    return {
        "by_condition_and_dataset": {
            f"{condition}/{ds}": metrics(part) for (condition, ds), part in sorted(grouped.items())
        },
        "by_claim_length": {
            f"{condition}/{ds}/{length}": metrics(part)
            for (condition, ds, length), part in sorted(lengths.items())
        },
        "interpretation": "Three original VitaminC classes. Strict JSON syntax and required-schema validity are reported separately. Invalid or incomplete judge outputs remain errors in primary metrics. Macro-F1 uses all three labels. Contrastive cases are dependent; paired bootstrap groups by source article.",
    }


def paired_compare(left, right, samples=2000, seed=20261129):
    def index(rows):
        indexed = {r["example_id"]: r for r in rows}
        if len(indexed) != len(rows):
            raise ValueError("Select exactly one condition per side before comparing")
        return indexed

    a, b = index(left), index(right)
    if not a or a.keys() != b.keys():
        raise ValueError("Paired comparison requires exactly the same nonempty example IDs")
    clusters = defaultdict(list)
    for key in sorted(a):
        if any(a[key][f] != b[key][f] for f in ("input_hash", "gold", "dataset", "group_id", "split")):
            raise ValueError(f"Paired reference/input mismatch: {key}")
        clusters[(a[key]["dataset"], a[key]["group_id"])].append(key)
    if len({r["dataset"] for r in a.values()}) != 1:
        raise ValueError("Report each dataset separately; select a dataset for paired comparison")
    keys = list(clusters)
    point_a, point_b = metrics(list(a.values())), metrics(list(b.values()))
    fields = (
        "macro_f1",
        "balanced_accuracy",
        "accuracy",
        "false_accept_rate",
        "json_valid_rate",
        "schema_valid_rate",
        "coverage",
    )
    draws = {f: [] for f in fields}
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        ids = [i for k in rng.integers(len(keys), size=len(keys)) for i in clusters[keys[k]]]
        ma, mb = metrics([a[i] for i in ids]), metrics([b[i] for i in ids])
        for f in fields:
            if ma[f] is not None and mb[f] is not None:
                draws[f].append(mb[f] - ma[f])
    differences = {}
    for f in fields:
        differences[f] = {
            "right_minus_left": point_b[f] - point_a[f]
            if point_a[f] is not None and point_b[f] is not None
            else None,
            "ci95": np.quantile(draws[f], [0.025, 0.975]).tolist() if draws[f] else None,
            "bootstrap_valid_samples": len(draws[f]),
        }
    return {
        "left": point_a,
        "right": point_b,
        "differences": differences,
        "cluster_count": len(keys),
        "bootstrap_samples": samples,
        "seed": seed,
        "pairing_sha256": digest(sorted(a)),
        "note": "Paired bootstrap over source-article groups. Lower false acceptance is better; higher accuracy/F1/format validity is better. Exploratory pilot intervals; no multiplicity adjustment.",
    }


def load_predictions(path, condition, dataset=None):
    return [
        r
        for r in read_jsonl(path)
        if r["condition"] == condition and (dataset is None or r["dataset"] == dataset)
    ]
