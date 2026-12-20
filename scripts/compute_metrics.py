#!/usr/bin/env python3
"""Compute the metrics from planning/README.md (§4.4) for the exported verifier signals and Qwen judge runs.

Inputs (default: artifacts/exports):
  qwen/<condition>/<dataset>/<split>/predictions.jsonl      judge predictions (M0, later M1/M2)
  verifier/<verifier>/<split>/<dataset>.jsonl                verifier signals (split dirs: dev, validation, train, test)
  gold/gold_labels.jsonl                                     from scripts/export_gold_labels.py

Qwen judge (per condition x dataset x split), computed with factcheck.metrics.metrics (project definitions):
  accuracy, macro-F1, balanced accuracy, per-class recall/precision/F1, false-accept rate (REFUTES/NEI predicted
  SUPPORTS), json_valid_rate, schema_valid_rate, coverage, accuracy on valid outputs, confusion matrix.
  Note: macro_f1 follows the project definition (all three labels; an empty class counts as F1 = 0), so it is
  depressed on binary-gold datasets (RAGTruth, HaluEval). macro_f1_reference_classes averages only over classes
  that occur in the gold labels,
  calibration (ECE, Brier, NLL; only if predictions carry a numeric `confidence`, otherwise null),
  optional group-bootstrap 95% CIs (--bootstrap N), paired deltas vs. the baseline condition when several
  conditions exist for the same dataset/split.

Verifier layer (per verifier x split x dataset; diagnostics, not thesis headline):
  availability (ok / missing / error counts and rates), AUROC of the score for gold SUPPORTS vs. not-SUPPORTS
  (binary auxiliary layer; only status=ok rows with a score), mean score per class,
  seven-way cohort (examples where all verifiers have ok / no error), conflict rate MiniCheck vs. AlignScore on raw
  scores (thresholds from configs/base.yaml `conflict_analysis`, default 0.5 +/- 0.05).

Outputs (default: artifacts/exports/metrics): metrics.json and four CSV summaries.
Run with the project venv:  .venv/bin/python scripts/compute_metrics.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factcheck.metrics import metrics as judge_metrics  # noqa: E402
from factcheck.metrics import paired_compare  # noqa: E402

SPLIT_DIRS = {"dev": "development", "validation": "validation", "train": "train", "test": "test"}
SPLIT_ORDER = {"dev": 0, "validation": 1, "train": 2, "test": 3}
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
SEED = 20261129


# ----------------------------------------------------------------------------- helpers


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_gold(path: Path) -> dict:
    if not path.is_file():
        sys.exit(f"Gold file not found: {path} (create it with scripts/export_gold_labels.py)")
    return {(r["split"], r["example_id"]): r for r in read_jsonl(path)}


def auroc(scores, positive) -> float | None:
    """Mann-Whitney AUROC with average ranks for ties."""
    scores = np.asarray(scores, dtype=float)
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    unique, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks_unique = np.cumsum(counts) - (counts - 1) / 2.0
    ranks = ranks_unique[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def quantile_ci(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if len(values) < 20:
        return None
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def clusters_from(keys):
    clusters = defaultdict(list)
    for index, key in enumerate(keys):
        clusters[key].append(index)
    return [np.asarray(v) for v in clusters.values()]


def resample_indices(clusters, rng):
    picks = rng.integers(len(clusters), size=len(clusters))
    return np.concatenate([clusters[i] for i in picks])


def conflict_rules(config_path: Path) -> dict:
    rules = {"minicheck": (0.5, 0.05), "alignscore": (0.5, 0.05)}
    try:
        import yaml

        data = yaml.safe_load(config_path.read_text())
        for name, rule in data["conflict_analysis"]["support_rules"].items():
            rules[name] = (float(rule["threshold"]), float(rule.get("uncertainty_margin", 0.0)))
    except Exception as exc:  # defaults are the documented project values
        print(f"note: using default conflict thresholds ({exc})", file=sys.stderr)
    return rules


# ----------------------------------------------------------------------------- Qwen judge


def calibration(rows):
    """ECE (10 bins), Brier and NLL of confidence vs. correctness; null if no numeric confidence is present."""
    pairs = []
    for r in rows:
        pred = r.get("prediction") if r.get("status") == "ok" else None
        conf = pred.get("confidence") if isinstance(pred, dict) else None
        if isinstance(conf, (int, float)) and 0.0 <= conf <= 1.0:
            pairs.append((float(conf), pred["label"] == r["gold"]["label"]))
    if not pairs:
        return {"available": False, "reason": "predictions carry no numeric `confidence` field"}
    conf = np.array([p[0] for p in pairs])
    correct = np.array([p[1] for p in pairs], dtype=float)
    edges = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    eps = 1e-12
    p_true = np.clip(np.where(correct == 1, conf, 1 - conf), eps, 1.0)
    return {
        "available": True,
        "n": len(pairs),
        "ece": float(ece),
        "brier": float(np.mean((conf - correct) ** 2)),
        "nll": float(-np.mean(np.log(p_true))),
    }


def binary_view(rows):
    """Supported vs. not-supported view (REFUTES and NOT ENOUGH INFO both count as "not supported").

    Invalid or errored outputs are never imputed: they count as a miss for the gold class (they lower the
    recalls and accuracy) and are excluded from precision, MCC and kappa, which use valid outputs only.
    Also reports the majority-class baseline, i.e. the accuracy of always answering the majority gold class.
    """
    n = len(rows)
    if not n:
        return {"n": 0}
    gold_pos = [r["gold"]["label"] != "SUPPORTS" for r in rows]  # positive = "not supported"
    pred = [r["prediction"]["label"] if r.get("status") == "ok" and r.get("prediction") else None for r in rows]
    tp = sum(g and p is not None and p != "SUPPORTS" for g, p in zip(gold_pos, pred))
    fn = sum(g and (p is None or p == "SUPPORTS") for g, p in zip(gold_pos, pred))
    tn = sum(not g and p == "SUPPORTS" for g, p in zip(gold_pos, pred))
    fp = sum(not g and p is not None and p != "SUPPORTS" for g, p in zip(gold_pos, pred))
    n_pos = tp + fn
    n_neg = sum(not g for g in gold_pos)
    recall_pos = tp / n_pos if n_pos else None  # share of not-supported items that were caught
    recall_neg = tn / n_neg if n_neg else None  # share of supported items that were accepted
    precision_pos = tp / (tp + fp) if tp + fp else None
    f1_pos = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    fn_s = n_neg - tn  # supported items not accepted (rejected or invalid)
    fp_s = sum(g and p == "SUPPORTS" for g, p in zip(gold_pos, pred))  # not-supported items accepted
    f1_neg = 2 * tn / (2 * tn + fp_s + fn_s) if 2 * tn + fp_s + fn_s else None
    valid = [(g, p) for g, p in zip(gold_pos, pred) if p is not None]
    vtp = sum(g and p != "SUPPORTS" for g, p in valid)
    vtn = sum(not g and p == "SUPPORTS" for g, p in valid)
    vfp = sum(not g and p != "SUPPORTS" for g, p in valid)
    vfn = sum(g and p == "SUPPORTS" for g, p in valid)
    denom = math.sqrt((vtp + vfp) * (vtp + vfn) * (vtn + vfp) * (vtn + vfn))
    mcc = (vtp * vtn - vfp * vfn) / denom if denom else None
    vn = len(valid)
    kappa = None
    if vn:
        observed = (vtp + vtn) / vn
        expected = ((vtp + vfp) * (vtp + vfn) + (vtn + vfn) * (vtn + vfp)) / vn**2
        kappa = (observed - expected) / (1 - expected) if expected != 1 else None
    majority = max(n_pos, n_neg) / n
    accuracy = (tp + tn) / n
    return {
        "n": n,
        "n_not_supported": n_pos,
        "n_supported": n_neg,
        "not_supported_share": n_pos / n,
        "invalid_outputs": sum(p is None for p in pred),
        "recall_not_supported": recall_pos,
        "recall_supported": recall_neg,
        "false_accept_rate": 1 - recall_pos if recall_pos is not None else None,
        "false_reject_rate": 1 - recall_neg if recall_neg is not None else None,
        "precision_not_supported": precision_pos,
        "f1_not_supported": f1_pos,
        "f1_supported": f1_neg,
        "macro_f1_binary": (f1_pos + f1_neg) / 2 if f1_pos is not None and f1_neg is not None else None,
        "balanced_accuracy_binary": (recall_pos + recall_neg) / 2 if recall_pos is not None and recall_neg is not None else None,
        "accuracy": accuracy,
        "majority_baseline_accuracy": majority,
        "accuracy_minus_majority_baseline": accuracy - majority,
        "mcc": mcc,
        "cohen_kappa": kappa,
        "confusion_binary": {"tp_not_supported": tp, "fn_not_supported": fn, "tn_supported": tn, "fp_supported": fp},
    }


BINARY_FIELDS = ("recall_not_supported", "recall_supported", "balanced_accuracy_binary", "macro_f1_binary", "mcc")


def qwen_group_bootstrap(rows, samples, rng):
    fields = ("accuracy", "macro_f1", "balanced_accuracy", "false_accept_rate")
    clusters = clusters_from([(r["dataset"], r.get("group_id") or r["example_id"]) for r in rows])
    draws = {f: [] for f in fields + BINARY_FIELDS}
    for _ in range(samples):
        idx = resample_indices(clusters, rng)
        sample = [rows[i] for i in idx]
        m = judge_metrics(sample)
        b = binary_view(sample)
        for f in fields:
            draws[f].append(m[f])
        for f in BINARY_FIELDS:
            draws[f].append(b[f])
    return {f"{f}_ci95": quantile_ci([x for x in draws[f] if x is not None]) for f in fields + BINARY_FIELDS}


def compute_qwen(exports: Path, bootstrap: int, baseline: str, conditions=None, splits=None):
    root = exports / "qwen"
    found = defaultdict(dict)  # (dataset, split) -> {condition: rows}
    if root.is_dir():
        for path in sorted(root.glob("*/*/*/predictions.jsonl")):
            condition, dataset, split = path.parts[-4], path.parts[-3], path.parts[-2]
            if (conditions and condition not in conditions) or (splits and split not in splits):
                continue
            rows = list(read_jsonl(path))
            if rows:
                found[(dataset, split)][condition] = rows
    result, rng = [], np.random.default_rng(SEED)
    for (dataset, split), by_condition in sorted(found.items(), key=lambda kv: (kv[0][0], SPLIT_ORDER.get(kv[0][1], 9))):
        for condition, rows in sorted(by_condition.items()):
            m = judge_metrics(rows)
            present = [v["f1"] for v in m["per_class"].values() if v["reference_count"]]
            m["macro_f1_reference_classes"] = float(np.mean(present)) if present else None
            entry = {
                "condition": condition,
                "dataset": dataset,
                "split": split,
                "judge": sorted({r.get("metadata", {}).get("generation", {}).get("id", "?") for r in rows}),
                "metrics": m,
                "binary": binary_view(rows),
                "calibration": calibration(rows),
            }
            if bootstrap:
                entry["bootstrap"] = {"samples": bootstrap, "unit": "group_id", **qwen_group_bootstrap(rows, bootstrap, rng)}
            if condition != baseline and baseline in by_condition:
                try:
                    entry["paired_vs_" + baseline] = paired_compare(
                        by_condition[baseline], rows, samples=bootstrap or 1000
                    )["differences"]
                except Exception as exc:
                    entry["paired_vs_" + baseline] = {"error": f"{type(exc).__name__}: {exc}"}
            result.append(entry)
    return result


# ----------------------------------------------------------------------------- verifiers


def compute_verifiers(exports: Path, gold: dict, bootstrap: int, rules: dict, splits=None):
    root = exports / "verifier"
    availability, status_by_example, scores_by_example = [], defaultdict(dict), defaultdict(dict)
    rng = np.random.default_rng(SEED)
    verifiers = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for verifier in verifiers:
        for split_dir in sorted((root / verifier).iterdir(), key=lambda p: SPLIT_ORDER.get(p.name, 9)):
            if split_dir.name not in SPLIT_DIRS or (splits and split_dir.name not in splits):
                continue
            split = SPLIT_DIRS[split_dir.name]
            for path in sorted(split_dir.glob("*.jsonl")):
                rows = list(read_jsonl(path))
                if not rows:
                    continue
                dataset = rows[0]["dataset"]
                counts = Counter(r["signal"]["status"] for r in rows)
                ok_scores, ok_pos, ok_groups, gold_missing = [], [], [], 0
                dist = Counter()
                for r in rows:
                    g = gold.get((split, r["example_id"]))
                    if g is None:
                        gold_missing += 1
                        continue
                    dist[g["gold_label"]] += 1
                    status_by_example[(split, dataset, r["example_id"])][verifier] = r["signal"]["status"]
                    if r["signal"]["status"] == "ok" and isinstance(r["signal"].get("score"), (int, float)):
                        ok_scores.append(float(r["signal"]["score"]))
                        ok_pos.append(g["gold_label"] == "SUPPORTS")
                        ok_groups.append((dataset, g.get("group_id") or r["example_id"]))
                        scores_by_example[(split, dataset, r["example_id"])][verifier] = float(r["signal"]["score"])
                n = len(rows)
                pos = np.array(ok_pos, dtype=bool)
                sc = np.array(ok_scores, dtype=float)
                entry = {
                    "verifier": verifier,
                    "split": split_dir.name,
                    "dataset": dataset,
                    "n": n,
                    "ok": counts.get("ok", 0),
                    "missing": counts.get("missing", 0),
                    "error": counts.get("error", 0),
                    "ok_rate": counts.get("ok", 0) / n,
                    "missing_rate": counts.get("missing", 0) / n,
                    "error_rate": counts.get("error", 0) / n,
                    "gold_distribution": dict(dist),
                    "gold_missing": gold_missing,
                    "n_scored_supported": int(pos.sum()),
                    "n_scored_not_supported": int((~pos).sum()),
                    "auroc_supported_vs_not": auroc(sc, pos) if len(sc) else None,
                    "mean_score_supported": float(sc[pos].mean()) if pos.any() else None,
                    "mean_score_not_supported": float(sc[~pos].mean()) if (~pos).any() else None,
                }
                if bootstrap and entry["auroc_supported_vs_not"] is not None:
                    clusters = clusters_from(ok_groups)
                    draws = []
                    for _ in range(bootstrap):
                        idx = resample_indices(clusters, rng)
                        draws.append(auroc(sc[idx], pos[idx]))
                    entry["auroc_ci95"] = quantile_ci(draws)
                availability.append(entry)

    # seven-way cohort ------------------------------------------------------------
    cohort = []
    grouped = defaultdict(dict)
    for (split, dataset, eid), by_verifier in status_by_example.items():
        grouped[(split, dataset)][eid] = by_verifier
    for (split, dataset), examples in sorted(grouped.items(), key=lambda kv: (SPLIT_ORDER.get(kv[0][0][:3], 9), kv[0][1])):
        with_data = sorted({v for e in examples.values() for v in e})
        complete = [e for e in examples.values() if len(e) == len(verifiers)]
        avail = [e for e in examples.values() if all(v in e for v in with_data)]
        cohort.append(
            {
                "split": split,
                "dataset": dataset,
                "examples": len(examples),
                "verifiers_expected": len(verifiers),
                "verifiers_with_data": with_data,
                "examples_with_all_verifiers_stored": len(complete),
                "all_ok": sum(all(s == "ok" for s in e.values()) for e in complete),
                "all_without_error": sum(all(s != "error" for s in e.values()) for e in complete),
                "any_error": sum(any(s == "error" for s in e.values()) for e in complete),
                "any_missing": sum(any(s == "missing" for s in e.values()) for e in complete),
                "examples_complete_over_available": len(avail),
                "all_ok_over_available": sum(all(s == "ok" for s in e.values()) for e in avail),
                "all_without_error_over_available": sum(all(s != "error" for s in e.values()) for e in avail),
            }
        )

    # conflicts MiniCheck vs AlignScore ------------------------------------------
    conflicts = []
    if "minicheck" in rules and "alignscore" in rules:
        (t_m, mg_m), (t_a, mg_a) = rules["minicheck"], rules["alignscore"]
        by_split = defaultdict(list)
        for (split, dataset, eid), s in scores_by_example.items():
            if "minicheck" in s and "alignscore" in s:
                by_split[(split, dataset)].append((s["minicheck"], s["alignscore"]))
        for (split, dataset), pairs in sorted(by_split.items(), key=lambda kv: (SPLIT_ORDER.get(kv[0][0][:3], 9), kv[0][1])):
            m = np.array([p[0] for p in pairs])
            a = np.array([p[1] for p in pairs])
            dm, da = m >= t_m, a >= t_a
            decisive = (np.abs(m - t_m) > mg_m) & (np.abs(a - t_a) > mg_a)
            disagree = dm != da
            conflicts.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "n_both_ok": len(pairs),
                    "agree_supported": int((dm & da).sum()),
                    "agree_not_supported": int((~dm & ~da).sum()),
                    "disagreement": int(disagree.sum()),
                    "disagreement_rate": float(disagree.mean()),
                    "n_both_decisive": int(decisive.sum()),
                    "disagreement_decisive": int((disagree & decisive).sum()),
                    "disagreement_rate_decisive": float((disagree & decisive).sum() / decisive.sum()) if decisive.any() else None,
                    "thresholds": {"minicheck": [t_m, mg_m], "alignscore": [t_a, mg_a]},
                }
            )
    return availability, cohort, conflicts


# ----------------------------------------------------------------------------- output


BIN_CSV = (
    "n_not_supported", "not_supported_share", "invalid_outputs", "majority_baseline_accuracy",
    "accuracy_minus_majority_baseline", "recall_not_supported", "recall_supported", "false_accept_rate",
    "false_reject_rate", "precision_not_supported", "f1_not_supported", "f1_supported", "macro_f1_binary",
    "balanced_accuracy_binary", "mcc", "cohen_kappa",
)


def write_csv(path: Path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: ("" if row.get(c) is None else row.get(c)) for c in columns})


def ci(value, i):
    return "" if not value else value[i]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exports-dir", type=Path, default=ROOT / "artifacts/exports")
    parser.add_argument("--gold", type=Path, help="default: <exports-dir>/gold/gold_labels.jsonl")
    parser.add_argument("--out", type=Path, help="default: <exports-dir>/metrics")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--bootstrap", type=int, default=0, help="group bootstrap samples for 95%% CIs (0 = off)")
    parser.add_argument("--baseline", default="M0", help="condition used as reference for paired comparisons")
    parser.add_argument("--conditions", nargs="+", help="only these judge conditions, e.g. M0 M1 (default: all found)")
    parser.add_argument("--splits", nargs="+", help="only these split directory names, e.g. dev test (default: all found)")
    args = parser.parse_args()
    exports = args.exports_dir
    out = args.out or exports / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    gold = load_gold(args.gold or exports / "gold/gold_labels.jsonl")

    qwen = compute_qwen(exports, args.bootstrap, args.baseline, args.conditions, args.splits)
    availability, cohort, conflicts = compute_verifiers(exports, gold, args.bootstrap, conflict_rules(args.config), args.splits)

    report = {
        "meta": {
            "exports_dir": str(exports),
            "bootstrap_samples": args.bootstrap,
            "conditions": args.conditions,
            "splits": args.splits,
            "seed": SEED,
            "note": "Metrics follow planning/README.md section 4.4. Judge metrics use factcheck.metrics.metrics; "
            "invalid outputs stay errors in the primary denominators. Verifier AUROC: gold SUPPORTS vs. not SUPPORTS, "
            "status=ok rows only; unavailable rows are reported via the availability columns, never imputed.",
        },
        "qwen": qwen,
        "verifier": availability,
        "verifier_cohort": cohort,
        "verifier_conflicts": conflicts,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    q_rows = []
    for e in qwen:
        m, b = e["metrics"], e.get("bootstrap", {})
        pc = m.get("per_class", {})
        q_rows.append(
            {
                "condition": e["condition"],
                "dataset": e["dataset"],
                "split": e["split"],
                "n": m["n"],
                "valid_outputs": m["valid_outputs"],
                "coverage": m["coverage"],
                "json_valid_rate": m["json_valid_rate"],
                "schema_valid_rate": m["schema_valid_rate"],
                "accuracy": m["accuracy"],
                "accuracy_on_valid_outputs": m["accuracy_on_valid_outputs"],
                "macro_f1": m["macro_f1"],
                "macro_f1_reference_classes": m["macro_f1_reference_classes"],
                "macro_f1_ci_lo": ci(b.get("macro_f1_ci95"), 0),
                "macro_f1_ci_hi": ci(b.get("macro_f1_ci95"), 1),
                "balanced_accuracy": m["balanced_accuracy"],
                "false_accept_rate": m["false_accept_rate"],
                **{f"recall_{label}": (pc.get(label) or {}).get("recall") for label in LABELS},
                **{f"bin_{k}": e["binary"].get(k) for k in BIN_CSV},
                **{f"bin_{k}_ci_lo": ci(b.get(f"{k}_ci95"), 0) for k in BINARY_FIELDS},
                **{f"bin_{k}_ci_hi": ci(b.get(f"{k}_ci95"), 1) for k in BINARY_FIELDS},
                "ece": e["calibration"].get("ece"),
                "brier": e["calibration"].get("brier"),
                "nll": e["calibration"].get("nll"),
            }
        )
    write_csv(out / "qwen_metrics.csv", q_rows, list(q_rows[0].keys()) if q_rows else ["condition"])
    v_rows = [
        {**e, "auroc_ci_lo": ci(e.get("auroc_ci95"), 0), "auroc_ci_hi": ci(e.get("auroc_ci95"), 1)} for e in availability
    ]
    write_csv(
        out / "verifier_metrics.csv",
        v_rows,
        ["verifier", "split", "dataset", "n", "ok", "missing", "error", "ok_rate", "missing_rate", "error_rate",
         "n_scored_supported", "n_scored_not_supported", "auroc_supported_vs_not", "auroc_ci_lo", "auroc_ci_hi",
         "mean_score_supported", "mean_score_not_supported", "gold_missing"],
    )
    write_csv(
        out / "verifier_cohort.csv",
        [{**c, "verifiers_with_data": ";".join(c["verifiers_with_data"])} for c in cohort],
        ["split", "dataset", "examples", "verifiers_expected", "verifiers_with_data", "examples_with_all_verifiers_stored",
         "all_ok", "all_without_error", "any_error", "any_missing", "examples_complete_over_available",
         "all_ok_over_available", "all_without_error_over_available"],
    )
    write_csv(
        out / "verifier_conflicts.csv",
        conflicts,
        ["split", "dataset", "n_both_ok", "agree_supported", "agree_not_supported", "disagreement", "disagreement_rate",
         "n_both_decisive", "disagreement_decisive", "disagreement_rate_decisive"],
    )
    print(f"qwen: {len(qwen)} blocks | verifier: {len(availability)} blocks | cohort: {len(cohort)} | conflicts: {len(conflicts)}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
