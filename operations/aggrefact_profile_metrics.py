"""Measure Dev performance, disagreement, complementarity and synthetic probe sensitivity."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import importlib.metadata
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from factcheck.io import digest, file_hash, read_jsonl, write_json, write_jsonl
from factcheck.schema import Signal

from aggrefact_profile_score import DATASETS, VERIFIERS, load_cohort


SEED = 20261129
SUPPORT = ("minicheck", "alignscore", "refchecker", "qafacteval")
PROBE_REVIEW_EXCLUSIONS = {
    "probe-e9d6bdd5f897415c276e": "Negation unter »determine if« ändert den Prüfauftrag zur Einhaltung der Vorgaben nicht eindeutig.",
}
RANGES = {"minicheck": (0, 1), "alignscore": (0, 1), "refchecker": (0, 1),
          "qafacteval": (0, 5), "entities": (0, 1), "similarity": (-1, 1)}


def checked_scores(run, cohort, rows, input_hash):
    index = {row["id"]: {} for row in rows}
    ledger = []
    for path in sorted((run / "parts" / cohort).glob("*/*/receipt.json")):
        receipt = json.loads(path.read_text())
        result_path = path.with_name("signals.jsonl")
        identity = receipt["identity"]
        if (identity["cohort"] != cohort or identity["input_sha256"] != input_hash
                or receipt["sha256"] != file_hash(result_path)):
            raise ValueError(f"Stale or corrupt shard {path}")
        data = read_jsonl(result_path)
        expected = [row["id"] for row in rows[identity["shard"]::identity["shards"]]]
        if [row["example_id"] for row in data] != expected or identity["ids"] != expected:
            raise ValueError(f"Shard does not contain its exact assigned inputs: {path}")
        names = set(identity["names"])
        for row in data:
            signals = row["signals"]
            if set(signals) != names or index[row["example_id"]].keys() & names:
                raise ValueError(f"Overlapping or incorrect signals in {path}")
            for name, result in signals.items():
                signal = Signal.model_validate(result)
                if signal.name != name:
                    raise ValueError(f"Wrong verifier name in {path}")
                index[row["example_id"]][name] = signal
        ledger.append({"job": receipt["job_id"], "receipt": str(path.relative_to(run)),
                       "sha256": file_hash(path), "statuses": receipt["statuses"]})
    incomplete = {name: sum(name not in scores for scores in index.values()) for name in VERIFIERS}
    if any(incomplete.values()):
        raise ValueError(f"Incomplete {cohort} signal shards: {incomplete}")
    return index, ledger


def merge_repairs(run, cohort, rows, input_hash, index):
    folder = run / "token_budget_repair"
    receipt = folder / "manifest.json"
    if not receipt.is_file():
        return {}
    manifest = json.loads(receipt.read_text())
    path = folder / "replacements.jsonl"
    if (manifest["original"][cohort]["input"] != input_hash or manifest["sha256"] != file_hash(path)):
        raise ValueError(f"Stale token-budget repair for {cohort}")
    counts = {dataset: Counter() for dataset in DATASETS}
    by_id = {row["id"]: row for row in rows}
    for item in read_jsonl(path):
        if item["cohort"] != cohort:
            continue
        eid, name = item["example_id"], item["name"]
        original = index[eid][name]
        replacement = Signal.model_validate(item["score"])
        if (original.status != "error" or replacement.status == "error" or replacement.name != name
                or item["original_error_sha256"] != digest(original.model_dump(mode="json"))):
            raise ValueError(f"Cannot replace {name} score for {eid}")
        index[eid][name] = replacement
        counts[by_id[eid]["dataset"]][name] += 1
    return {"job_id": manifest["job_id"], "manifest_sha256": file_hash(receipt), "counts": counts,
            "unresolved": [r for r in manifest["unresolved"] if r["cohort"] == cohort]}


def support_curves(y, x):
    valid = np.isfinite(x)
    ys, xs = y[valid], x[valid]
    both = len(np.unique(ys)) == 2
    return {
        "n": int(valid.sum()), "n_supports": int(ys.sum()),
        "auroc": float(roc_auc_score(ys, xs)) if both else None,
        "auprc_supports": float(average_precision_score(ys, xs)) if both else None,
        "auprc_not_supported": float(average_precision_score(1-ys, -xs)) if both else None,
    }


def decision_metrics(y, p):
    available = np.isfinite(p)
    found = {value: (int(np.sum((y == value) & available & (p == value))),
                     int(np.sum((y == value) & available)), int(np.sum(y == value))) for value in (0, 1)}
    report = {"coverage": float(np.mean(available)) if len(y) else None,
              "tp": found[1][0], "tn": found[0][0],
              "classified_positive": found[1][1], "classified_negative": found[0][1],
              "gold_positive": found[1][2], "gold_negative": found[0][2]}
    report.update({name: correct / denominator if denominator else None
                   for name, (correct, classified, total), denominator in [
                       ("tpr", found[1], found[1][1]), ("tnr", found[0], found[0][1]),
                       ("tpr_with_abstentions", found[1], found[1][2]),
                       ("tnr_with_abstentions", found[0], found[0][2]),
                   ]})
    return report


def select_threshold(y, x):
    present = np.isfinite(x)
    y, x = y[present], x[present]
    if len(np.unique(y)) != 2:
        return None
    thresholds = np.append(np.unique(x), np.nextafter(x.max(), np.inf))
    def rank(threshold):
        pred = x >= threshold
        tpr, tnr = np.mean(pred[y == 1]), np.mean(~pred[y == 0])
        return (tpr + tnr, -abs(tpr-tnr), threshold)
    return float(max(thresholds, key=rank))


def numeric_scores(rows, scores):
    return np.array([[scores[r["id"]][v].score
                      if scores[r["id"]][v].status == "ok" and scores[r["id"]][v].score is not None
                      else np.nan for v in VERIFIERS] for r in rows], dtype=float)


def describe_scores(x, name):
    finite = x[np.isfinite(x)]
    low, high = RANGES[name]
    return {"minimum": float(finite.min()) if len(finite) else None,
            "maximum": float(finite.max()) if len(finite) else None,
            "quantiles_05_25_50_75_95": np.quantile(finite, [.05, .25, .50, .75, .95]).tolist() if len(finite) else None,
            "unique_scores": len(np.unique(finite)),
            "near_lower_bound": float(np.mean(abs(finite-low) <= .01*(high-low))) if len(finite) else None,
            "near_upper_bound": float(np.mean(abs(finite-high) <= .01*(high-low))) if len(finite) else None,
            "out_of_expected_range": int(np.sum((finite < low) | (finite > high)))}


def runtime(rows, scores, name):
    signals = [scores[row["id"]][name] for row in rows]
    seconds = [item.elapsed_seconds for item in signals if item.status == "ok" and item.score is not None]
    return {"status": dict(Counter(item.status for item in signals)), "n_timed_scores": len(seconds),
            "mean_seconds": float(np.mean(seconds)) if seconds else None,
            "median_seconds": float(np.median(seconds)) if seconds else None,
            "p95_seconds": float(np.quantile(seconds, .95)) if seconds else None,
            "total_signal_seconds_all_statuses": sum(item.elapsed_seconds for item in signals)}


def folds_for_dataset(rows, dataset):
    y = np.array([row["label"] for row in rows])
    groups = np.array([row["source_group"] for row in rows])
    split = (LeaveOneGroupOut() if dataset == "MeetingBank"
             else StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED))
    for train, held in split.split(y, y, groups):
        if len(np.unique(y[train])) != 2 or set(groups[train]) & set(groups[held]):
            raise ValueError("Invalid grouped Dev fold")
        yield train, held


def oof_thresholds(y, x, folds):
    pred = np.full(x.shape, np.nan)
    thresholds = []
    best = np.full(len(y), -1, dtype=int)
    probe_fold = np.full(len(y), -1, dtype=int)
    for fold, (train, held) in enumerate(folds):
        current = [select_threshold(y[train], x[train, v]) for v in range(len(VERIFIERS))]
        thresholds.append(current)
        candidates = []
        for v, threshold in enumerate(current):
            if threshold is None:
                continue
            available = held[np.isfinite(x[held, v])]
            pred[available, v] = x[available, v] >= threshold
            candidates.append((support_curves(y[train], x[train, v])["auroc"], -v))
        if candidates:
            best[held] = -max(candidates)[1]
        probe_fold[held] = fold
    return pred, thresholds, best, probe_fold


def evaluate_regression(y, x, folds):
    fit_names = {"all": list(range(len(VERIFIERS)))}
    fit_names.update({f"without_{name}": [k for k in range(len(VERIFIERS)) if k != j]
                      for j, name in enumerate(VERIFIERS)})
    result = {}
    predictions = {}
    for run_name, columns in fit_names.items():
        p = np.full(len(y), np.nan)
        for train, held in folds:
            model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                                  StandardScaler(), LogisticRegression(C=1, max_iter=5000, random_state=SEED))
            model.fit(x[train][:, columns], y[train])
            p[held] = model.predict_proba(x[held][:, columns])[:, 1]
        result[run_name] = support_curves(y, p)
        predictions[run_name] = p
    for name in VERIFIERS:
        report = result[f"without_{name}"]
        report["delta_auroc_all_minus_without"] = result["all"]["auroc"] - report["auroc"]
    return result, predictions


def pairwise_metrics(y, x, pred):
    result = {}
    for a, b in combinations(range(len(VERIFIERS)), 2):
        va, vb = VERIFIERS[a], VERIFIERS[b]
        scores = np.isfinite(x[:, a]) & np.isfinite(x[:, b])
        valid = np.isfinite(pred[:, a]) & np.isfinite(pred[:, b])
        corr = (float(spearmanr(x[scores, a], x[scores, b]).statistic)
                if np.unique(x[scores, a]).size > 1 and np.unique(x[scores, b]).size > 1 else None)
        ea, eb = (y[valid] != pred[valid, j] for j in (a, b))
        kappa = float(cohen_kappa_score(ea, eb)) if len(ea) and np.unique(np.r_[ea, eb]).size > 1 else None
        result[f"{va}/{vb}"] = {"paired_scores": int(scores.sum()), "spearman": corr,
                                 "paired_decisions": int(valid.sum()),
                                 "error_agreement": float(np.mean(ea == eb)) if len(ea) else None,
                                 "error_kappa": kappa,
                                 "decision_disagreement": float(np.mean(pred[valid, a] != pred[valid, b]))
                                 if valid.any() else None,
                                 "both_wrong": int(np.sum(ea & eb))}
    return result


def complementarity(y, pred, best):
    n_usable = n_wrong = n_rescued = 0
    best_models = Counter()
    for gold, decisions, winner in zip(y, pred, best, strict=True):
        if winner == -1 or not np.isfinite(decisions[winner]):
            continue
        others = np.delete(decisions, winner)
        if not np.any(np.isfinite(others)):
            continue
        best_models[VERIFIERS[winner]] += 1
        n_usable += 1
        if decisions[winner] != gold:
            n_wrong += 1
            n_rescued += int(np.any(others == gold))
    return {"n_usable": n_usable, "best_model_wrong": n_wrong, "rescued": n_rescued,
            "fraction_of_usable": n_rescued / n_usable if n_usable else None,
            "fraction_of_best_model_errors": n_rescued / n_wrong if n_wrong else None,
            "reference_verifier_counts": best_models}


def conflict_rates(y, pred, names):
    indices = [VERIFIERS.index(name) for name in names]
    decisions = pred[:, indices]
    usable = np.sum(np.isfinite(decisions), axis=1) >= 2
    conflict = np.any(decisions == 0, axis=1) & np.any(decisions == 1, axis=1)
    aggregate = {"n_with_two_decisions": int(usable.sum()), "n_conflict": int(conflict.sum()),
                 "rate": float(np.mean(conflict[usable])) if usable.any() else None,
                 "conflicts_by_gold": {value: int(np.sum(conflict & (y == value))) for value in (0, 1)}}
    return aggregate, conflict


def analyze_dev(rows, scores, dataset):
    y = np.array([row["label"] for row in rows])
    x = numeric_scores(rows, scores)
    folds = list(folds_for_dataset(rows, dataset))
    pred, thresholds, best, assigned_fold = oof_thresholds(y, x, folds)
    regressions, regression_scores = evaluate_regression(y, x, folds)
    conflicts, conflict = conflict_rates(y, pred, SUPPORT)
    all_conflicts, _ = conflict_rates(y, pred, VERIFIERS)
    by_verifier = {}
    for v, name in enumerate(VERIFIERS):
        by_verifier[name] = support_curves(y, x[:, v]) | decision_metrics(y, pred[:, v]) | {
            "thresholds_by_fold": [t[v] for t in thresholds],
            "distribution": describe_scores(x[:, v], name), "runtime": runtime(rows, scores, name),
        }
    per_example = [{"id": row["id"], "dataset": dataset, "source_group": row["source_group"],
                   "label": row["label"], "fold": int(assigned_fold[i]),
                   "status": {v: scores[row["id"]][v].status for v in VERIFIERS},
                   "elapsed_seconds": {v: scores[row["id"]][v].elapsed_seconds for v in VERIFIERS},
                   "scores": dict(zip(VERIFIERS, [float(k) if np.isfinite(k) else None for k in x[i]])),
                   "decisions": dict(zip(VERIFIERS, [int(k) if np.isfinite(k) else None for k in pred[i]])),
                   "natural_conflict": bool(conflict[i]),
                   "logistic": {key: float(item[i]) for key, item in regression_scores.items()}}
                   for i, row in enumerate(rows)]
    report = {"n": len(rows), "source_groups": len({row["source_group"] for row in rows}),
              "support_prevalence": float(y.mean()), "verifiers": by_verifier,
              "pairwise": pairwise_metrics(y, x, pred),
              "complementarity": complementarity(y, pred, best),
              "logistic_leave_one_out": regressions,
              "natural_support_conflicts": conflicts, "all_thresholded_cues_disagreement": all_conflicts,
              "folds": [{"held_rows": len(held), "held_groups": len({rows[i]["source_group"] for i in held}),
                         "held_not_supported": int(np.sum(y[held] == 0)),
                         "held_supported": int(np.sum(y[held] == 1)),
                         "train_rows": len(train)} for train, held in folds]}
    return report, per_example, thresholds


def analyze_probes(rows, scores, parent, thresholds):
    result = {}
    per_example = []
    for dataset in DATASETS:
        part = [r for r in rows if r["dataset"] == dataset]
        x = numeric_scores(part, scores)
        per_type = {}
        for kind in sorted({r["type"] for r in part}):
            indices = [i for i, r in enumerate(part) if r["type"] == kind]
            eligible = [i for i in indices if part[i]["id"] not in PROBE_REVIEW_EXCLUSIONS]
            desc = {"n": len(eligible), "groups": len({part[i]["source_group"] for i in eligible}),
                    "parents": len({part[i]["parent_id"] for i in eligible}), "verifiers": {}}
            for j, name in enumerate(VERIFIERS):
                p_correct = p_total = parent_passes = pair_success = 0
                changes = []
                for i in indices:
                    probe = part[i]
                    old = parent[probe["parent_id"]]
                    threshold = thresholds[dataset][old["fold"]][j]
                    signal = scores[probe["id"]][name]
                    raw_score = float(x[i, j]) if np.isfinite(x[i, j]) else None
                    predicted = int(raw_score >= threshold) if raw_score is not None and threshold is not None else None
                    primary = probe["id"] not in PROBE_REVIEW_EXCLUSIONS
                    if primary:
                        correct = predicted == probe["label"]
                        p_total += predicted is not None
                        p_correct += correct
                        if old["decisions"][name] == 1:
                            parent_passes += 1
                            pair_success += correct
                        if raw_score is not None and old["scores"][name] is not None:
                            changes.append(raw_score - old["scores"][name])
                    per_example.append({"id": probe["id"], "parent_id": probe["parent_id"],
                                        "dataset": dataset, "source_group": probe["source_group"],
                                        "type": kind, "label": probe["label"], "verifier": name,
                                        "score": raw_score, "prediction": predicted,
                                        "status": signal.status, "elapsed_seconds": signal.elapsed_seconds,
                                        "primary_included": primary,
                                        "parent_prediction": old["decisions"][name], "threshold": threshold})
                desc["verifiers"][name] = {
                    "n_scored": p_total, "n_correct": p_correct, "n_unavailable": len(eligible)-p_total,
                    "accuracy": p_correct / p_total if p_total else None,
                    "accuracy_all_probes": p_correct / len(eligible) if eligible else None,
                    "parent_supported_n": parent_passes, "both_correct_n": pair_success,
                    "accuracy_given_correct_parent": pair_success / parent_passes if parent_passes else None,
                    "mean_score_change": float(np.mean(changes)) if changes else None,
                }
            per_type[kind] = desc
        result[dataset] = per_type
    return result, per_example


def table_cell(value):
    return "–" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def make_markdown(result):
    chunks = ["# Verifier-Profiling auf LLM-AggreFact Dev\n",
              "Messung pro Teilbenchmark. AUROC und Average Precision verwenden verfügbare Rohscores. "
              "Die Schwellen, das jeweils beste Einzelsignal und alle logistischen Modelle werden "
              "in jedem Fold auf anderen Dev-Quellgruppen bestimmt. TPR und TNR verwenden verfügbare "
              "Entscheidungen. Coverage zeigt, für welchen Anteil eine Entscheidung vorliegt.\n",
              "MeetingBank enthält nur fünf Quellgruppen. Die Zahlen dienen der explorativen "
              "Auswahl. Korrelation und Konflikte werden auf jeweils gemeinsam verfügbaren Signalen berechnet.\n",
              "Die Zeitmessung umfasst verzögertes Modellladen im ersten Aufruf. Worker-Start vor "
              "der Messung und Slurm-Wartezeit gehen nicht ein. Hardware kann sich unterscheiden.\n"]
    exclusions = result.get("probe_review_exclusions", [])
    if exclusions:
        chunks.append("Von der Fehlertyp-Matrix ausgeschlossene Fälle nach Sichtprüfung der Eingaben")
        chunks.append("")
        chunks.extend(f"- {row['dataset']}, {row['type']}, `{row['id']}` – {row['reason']}" for row in exclusions)
        chunks.append("")
    def table(headers, rows):
        chunks.append("| " + " | ".join(headers) + " |\n| " + " | ".join(["---"]*len(headers)) + " |")
        chunks.extend("| " + " | ".join(map(table_cell, row)) + " |" for row in rows)
        chunks.append("")
    for dataset in DATASETS:
        report = result["dev"][dataset]
        chunks.append(f"## {dataset}\n")
        chunks.append(f"{report['n']} Paare aus {report['source_groups']} Quellgruppen. "
                      f"Anteil gestützter Paare {report['support_prevalence']:.1%}.\n")
        recovered = result.get("token_budget_repairs", {}).get("dev", {}).get("counts", {}).get(dataset, {})
        if recovered:
            chunks.append("Nachberechnung an Tokenlimits: "
                          + ", ".join(f"{name} {n}" for name, n in recovered.items())
                          + ". Die Anfangsausgaben und ausgeführten Fenstergrößen sind im Laufprotokoll erhalten.\n")
        table(["Signal", "AUROC", "AP gestützt", "AP nicht gestützt", "TPR", "TNR", "Coverage", "Ø Sek.", "Median Sek.", "P95 Sek."],
              ([name, m["auroc"], m["auprc_supports"], m["auprc_not_supported"], m["tpr"], m["tnr"],
                m["coverage"], m["runtime"]["mean_seconds"], m["runtime"]["median_seconds"], m["runtime"]["p95_seconds"]]
               for name, m in report["verifiers"].items()))
        chunks.append("### Verteilung und Ausfälle\n")
        table(["Signal", "Min", "Median", "Max", "Verschiedene Werte", "Nahe Untergrenze", "Nahe Obergrenze", "Fehlend", "Fehler"],
              ([name, d["minimum"], d["quantiles_05_25_50_75_95"][2] if d["quantiles_05_25_50_75_95"] else None,
                d["maximum"], d["unique_scores"], d["near_lower_bound"], d["near_upper_bound"],
                m["runtime"]["status"].get("missing", 0), m["runtime"]["status"].get("error", 0)]
               for name, m in report["verifiers"].items() for d in [m["distribution"]]))
        c = report["natural_support_conflicts"]
        all_cues = report["all_thresholded_cues_disagreement"]
        rescue = report["complementarity"]
        chunks.append(f"**Konflikte:** {c['n_conflict']}/{c['n_with_two_decisions']} Fälle mit mindestens zwei "
                      f"verfügbaren Entscheidungen der vier Unterstützungsverifier. Unter Einbezug "
                      f"der beiden Schwellenwerte für Entity-Präsenz und Ähnlichkeit sind es "
                      f"{all_cues['n_conflict']}/{all_cues['n_with_two_decisions']}. **Komplementarität:** "
                      f"{rescue['rescued']}/{rescue['n_usable']} vergleichbare Fälle mit Fehler des besten "
                      f"Einzelsignals und mindestens einem richtigen anderen Signal "
                      f"({rescue['rescued']}/{rescue['best_model_wrong']} seiner Fehler).\n")
        table(["Paar", "N Scores", "Spearman", "N Entscheidungen", "Fehlerübereinstimmung", "Fehler-κ", "Uneinigkeit"],
              ([name, m["paired_scores"], m["spearman"], m["paired_decisions"], m["error_agreement"], m["error_kappa"],
                m["decision_disagreement"]] for name, m in report["pairwise"].items()))
        chunks.append("### Inkrementeller Wert\n")
        table(["Logistische Regression", "AUROC", "AP gestützt", "Δ AUROC (alle − ohne)"],
              ([name, m["auroc"], m["auprc_supports"], m.get("delta_auroc_all_minus_without")]
               for name, m in report["logistic_leave_one_out"].items()))
        if dataset in result["probes"]:
            chunks.append("### Fehlertypen\n")
            chunks.append("Korrekte Entscheidungen pro alle Proben des jeweiligen Typs. "
                          "Bei Paraphrasen zählt erhaltene Unterstützung, sonst Ablehnung der Änderung. "
                          "Proben beruhen auf gezielten Regeln und teilen teils Elternclaims oder Quellen.\n")
            table(["Fehlertyp", "Paare", "Elternclaims", "Quellgruppen", *VERIFIERS],
                  ([name, m["n"], m["parents"], m["groups"],
                    *(f"{m['verifiers'][v]['n_correct']}/{m['n']}" for v in VERIFIERS)]
                   for name, m in result["probes"][dataset].items()))
            chunks.append("Die folgende Tabelle zählt korrekte Proben unter den Paaren, deren "
                          "gestützter Ausgangsclaim richtig erkannt wurde. Fehlende Entscheidungen "
                          "in der Probe gehen als Misserfolg ein. Dadurch wird beispielsweise "
                          "eine pauschale Ablehnung von Zahlendrehern als Erfolg nur dann "
                          "sichtbar, wenn das Signal die Originale gestützt hat.\n")
            table(["Fehlertyp", *VERIFIERS],
                  ([name, *(f"{m['verifiers'][v]['both_correct_n']}/{m['verifiers'][v]['parent_supported_n']}"
                             if m['verifiers'][v]['parent_supported_n'] else None for v in VERIFIERS)]
                   for name, m in result["probes"][dataset].items()))
    return "\n".join(chunks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    rows, input_hash = load_cohort(args.input, "dev")
    scores, ledger = checked_scores(args.run, "dev", rows, input_hash)
    repairs = merge_repairs(args.run, "dev", rows, input_hash, scores)
    findings = {"dev": {}, "probes": {}, "dev_sha256": input_hash, "signal_shards": {"dev": ledger},
                "token_budget_repairs": {"dev": repairs},
                "analysis_sha256": file_hash(Path(__file__)),
                "versions": {p: importlib.metadata.version(p) for p in ("scikit-learn", "scipy", "numpy")},
                "retained_positive_definition": "label 1 means supported; average precision (AP) is noninterpolated AUPRC",
                "threshold_rule": "train-fold max balanced accuracy; ties prefer similar TPR/TNR, then higher threshold",
                "regression_rule": "same grouped folds; train-fold median imputation + missing indicators + scaling; L2 logistic C=1",
                "default_rate_denominator": "available verifier decisions; coverage and rates counting abstentions as failures provided",
                "timing": "per-example score time as recorded by runner; includes lazy initialization, excludes eager "
                          "worker startup and Slurm wait; hardware may differ",
                "seed": SEED}
    predictions, thresholds = [], {}
    for dataset in DATASETS:
        part = [r for r in rows if r["dataset"] == dataset]
        summary, per_example, thresholds[dataset] = analyze_dev(part, scores, dataset)
        findings["dev"][dataset] = summary
        predictions.extend(per_example)
    probes_per_example = []
    if not args.dev_only:
        probes, probe_hash = load_cohort(args.input, "probe")
        probe_scores, probe_ledger = checked_scores(args.run, "probe", probes, probe_hash)
        findings["token_budget_repairs"]["probe"] = merge_repairs(
            args.run, "probe", probes, probe_hash, probe_scores)
        findings["probe_sha256"] = probe_hash
        findings["probe_review_exclusions"] = [
            {"id": row["id"], "dataset": row["dataset"], "type": row["type"],
             "reason": PROBE_REVIEW_EXCLUSIONS[row["id"]]}
            for row in probes if row["id"] in PROBE_REVIEW_EXCLUSIONS
        ]
        findings["signal_shards"]["probe"] = probe_ledger
        findings["probes"], probes_per_example = analyze_probes(
            probes, probe_scores, {r["id"]: r for r in predictions}, thresholds)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        target = Path(temp) / "report"
        target.mkdir(mode=0o700)
        write_json(target / "metrics.json", findings)
        write_jsonl(target / "dev_predictions.jsonl", predictions)
        write_jsonl(target / "probe_predictions.jsonl", probes_per_example)
        (target / "report.md").write_text(make_markdown(findings), encoding="utf-8")
        target.rename(args.output)
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
