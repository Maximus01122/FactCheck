# Methodische Festlegungen (Judge + Verifier)

Untersuchungsgegenstand: **Claim + bereitgestellte Evidenz (Oracle-Source) → Label**. Gold und Metadaten bleiben außerhalb der Modelleingabe (`Example.judge_input()`).

Experimentdesign, Frozen-Test-Bundle und RQs: [planning/README.md](../planning/README.md).

## Daten

- Kanonisches Format: `Example` in `src/factcheck/schema.py` (Splits: `train`, `validation`, `development`, `external_transfer`, `test`).
- `factcheck prepare` erwartet `data.custom_jsonl` und schreibt Partitionen nach `artifacts/data/`.
- **Adapter** in `src/factcheck/adapters/`: VitaminC, WiCE, RAGTruth, SciFact, HaluEval → gemeinsames `Example`-JSONL via `scripts/build_benchmark_bundle.py` (`data/benchmark_bundle.example.yaml`). VitaminC zusätzlich `scripts/build_vitaminc_split.py`.
- Readiness: zehn feste **VitaminC-Dev**-Fälle (`data/readiness_source.lock.json`), nur Techniktests — kein Benchmark.

## Bedingungen

- **M0:** Claim + Source → Judge (JSON, drei Klassen).
- **M1 / M2:** Claim + Source + vorab berechnete `verifier_signals` → derselber Basis-Judge; M2 zusätzlich Score-Semantik im Systemprompt.

Modellrevision, Prompt, Decoding und Thinking-Einstellungen bleiben zwischen Bedingungen gleich; nur die Signalzugabe variiert.

## Verifier

Sieben Scorer in `configs/base.yaml` unter `conditions.M1` (und M2, M4–M6): MiniCheck-7B, Lynx, AlignScore, QAFactEval, RefChecker, Entity-Overlap, MiniLM-Cosinus. Templates: `condition_prompts` → `prompts/m0.txt` … `m2.txt`. Literatur: [README.md](../README.md).

## JSON und Metriken

Ausgabe: `label`, `explanation`, `evidence_ids` (`prompts/judge.schema.json`). Keine JSON-Reparatur; `schema_valid` vs. `json_valid` getrennt.

Primäre Klassifikationsmetriken inkl. ungültiger Ausgaben; `false_accept_rate` für REFUTES/NEI fälschlich als SUPPORTS; gepaarte Vergleiche mit gruppenbasiertem Bootstrap (`group_id`).

## Konfliktanalyse

Optional (`conflict_analysis` in der Config): natürliche Uneinigkeit zwischen Verifiern mit dokumentierten Schwellen auf **Rohscores**; Hilfssignale (Entity/Ähnlichkeit) nicht als Support-Stimmen. Implementierung: `src/factcheck/conflicts.py`.