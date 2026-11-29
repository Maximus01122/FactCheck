# FactCheck: VitaminC-Pilot

Der Pilot vergleicht **Qwen/Qwen3.5-4B allein** mit **demselben Judge und vorab berechneten Verifier-Signalen**. Eingabe ist jeweils genau ein Claim und sein Source-Text. Die Referenz ist das unveränderte VitaminC-Label: `SUPPORTS`, `REFUTES` oder `NOT ENOUGH INFO`.

## Die 1.000 Pilotbeispiele

| Eigenschaft | Festlegung |
|---|---|
| Datensatz | `tals/vitaminc`, offizieller **Testsplit** |
| Revisionstyp | ausschließlich `real` |
| Stichprobe | genau 1.000 Claim–Source-Paare, 1.000 unterschiedliche Eingabepaare |
| Zusammensetzung | 500 SUPPORTS, 299 REFUTES, 201 NOT ENOUGH INFO |
| Kontrastfälle / Artikel | 323 vollständige `case_id`-Gruppen aus 256 Wikipedia-Artikeln |
| Stichproben-Seed | 20261129 |
| Auswahl | reproduzierbare Auswahl vollständiger Kontrastgruppen; kein künstlicher Klassenausgleich |
| Datenversion | `data/vitaminc_source.lock.json`: feste Hugging-Face-Revision und SHA-256 der Quelldatei |

Ein VitaminC-Beispiel ist bereits ein Claim–Source-Paar. Der Claim wird für MiniCheck/AlignScore als eine Einheit übergeben; RefChecker darf daraus seine Triplets extrahieren. Goldlabel, Fallnummern und sonstige Datensatzmetadaten gelangen nicht in den Judge-Prompt.

Die unveränderte heruntergeladene Original-Testdatei enthält auch synthetische Revisionen. **Nur die gefilterten 1.000 realen Beispiele werden den Modellen vorgelegt.** Der Pilot bereitet keine Trainings-/Validierungsdaten und keinen zusätzlichen finalen Testsatz vor. Die verwendeten Testfälle gelten anschließend als für den Piloten verbraucht; sie sind kein unberührter späterer Abschlusstest.

## Ablauf

| Reihenfolge | Bedingung | Verarbeitung |
|---|---|---|
| 1 | **J0: Judge allein** | Alle 1.000 Beispiele: Claim + Source → Qwen → JSON |
| 2a | Signale vorberechnen | Alle 1.000 Beispiele durch sämtliche konfigurierten Verifier/Signale; Ergebnisse speichern und cachen |
| 2b | **JE: Judge mit Ensemble** | Dieselben 1.000 Beispiele: Claim + Source + gespeicherte Signale → derselbe Qwen → dasselbe JSON-Schema |
| 3 | Vergleich | Gepaarter Vergleich von J0 und JE; separate Format- und Klassifikationsmetriken |

Der Systemprompt, Modellcheckpoint und die Generierungseinstellungen bleiben identisch. In J0 enthält die Eingabe nur `claim` und `source`; in JE kommt `verifier_signals` hinzu. Standard ist deterministische Generierung ohne Thinking. Der Pilot trainiert weder den Judge noch die Verifier.

## Start

Auf dem LMU-Cluster liegt der Git-Checkout unter `/nfs/data8/fuchs/FactCheck`. Dort ist `configs/cluster.yaml` mit getrennten Umgebungen für moderne Modelle und Legacy-Worker vorgesehen. Rechenarbeit erfolgt ausschließlich über Slurm. Einrichtung, echte Tests mit zehn getrennten VitaminC-Entwicklungsbeispielen und Pilotstart sind in [docs/cluster.md](docs/cluster.md) beschrieben; aktuelle Prüfergebnisse stehen in [docs/validation.md](docs/validation.md).

Im Projekt ist eine Python-3.12-Umgebung unter `.venv` eingerichtet. Für eine Neuinstallation:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt -e '.[models,train,test]'
```

Die konfigurierte Datenstichprobe vorbereiten beziehungsweise prüfen:

```bash
source .venv/bin/activate
export PYTHONHASHSEED=20261129
factcheck --config configs/pilot.yaml prepare
factcheck --config configs/pilot.yaml doctor
```

Nach Vorbereitung der unten beschriebenen Legacy-Worker startet **ein Befehl beide realen Modellläufe in der festgelegten Reihenfolge**. Die benötigten Hugging-Face-Gewichte werden bei ihrem ersten Einsatz geladen:

Der Gesamtstart prüft zuerst, ob die benötigten Worker-Programme, Repository-Verzeichnisse und konfigurierten QA-Modellartefakte vorhanden sind. Fehlende Vorbereitungen werden vor einem teuren ersten Judge-Lauf gemeldet. Diese Prüfung ersetzt keinen vollständigen Integrationstest der Legacy-Modelle.

```bash
factcheck --config configs/pilot.yaml pilot
```

Ein unterbrochener Pilot lässt sich über seinen übergeordneten Laufordner fortsetzen:

```bash
factcheck --config configs/pilot.yaml pilot --resume-run runs/PILOT_RUN
```

Bereits gespeicherte Judge-Ausgaben werden übersprungen. Erfolgreiche Signalberechnungen werden aus dem Cache wiederverwendet. Nach abgeschlossener Signalphase speichert der Pilot eine eigene unveränderlich geprüfte Feature-Kopie; damit benötigt eine Wiederaufnahme der zweiten Judge-Phase keine erneute Ausführung der Verifier.

Alternativ können die zwei Bedingungen einzeln gestartet werden, etwa zunächst ausschließlich der Judge ohne installierte Legacy-Worker:

```bash
factcheck --config configs/pilot.yaml evaluate --split pilot_evaluation --conditions J0
factcheck --config configs/pilot.yaml score --split pilot_evaluation --conditions JE
factcheck --config configs/pilot.yaml evaluate --split pilot_evaluation --conditions JE
```

Die einzeln gestarteten Läufe werden nicht automatisch in einen später neu gestarteten `pilot`-Gesamtlauf übernommen. Der Gesamtlauf verwaltet seine eigenen zwei Judge-Läufe und deren Wiederaufnahme.

## Verifier und Signale

| Komponente | Modell / Quelle |
|---|---|
| MiniCheck | `lytang/MiniCheck-Flan-T5-Large` |
| AlignScore | `yzha/AlignScore`, `AlignScore-large.ckpt`, ursprüngliche Modellklasse und expliziter NLI-Kopf |
| QAFactEval | ursprüngliches Salesforce-Repository und originale QA-/LERC-QUIP-Artefakte |
| RefChecker | `dongyru/Mistral-7B-Claim-Extractor` + `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` |
| Entity-Präsenz | `spacy/en_core_web_lg` |
| Semantische Ähnlichkeit | `sentence-transformers/all-MiniLM-L6-v2` |

Hugging-Face-Revisionen sind in `configs/models.lock.json` festgehalten. Verifier laufen nacheinander und werden vor dem Judge freigegeben. Fehlende Scores erscheinen im Prompt als `null`, niemals künstlich als 0. Technische Signalfehler brechen die Standardkonfiguration sichtbar ab. Status, Gründe, Teilprüfungen und weitere Rohdetails bleiben in den gespeicherten Signalergebnissen erhalten.

Der Judge-Prompt enthält ausschließlich Aufgabenstellung, Claim, Source und je Verifier den finalen `score` sowie eine kurze `scale`-Angabe. Stärken-/Schwächenbeschreibungen, Verfahrensbeschreibungen, lokale Labels, Triplets, QA-Anzahlen und andere Zwischenstatistiken werden nicht übergeben. Die Skalen stehen separat unter `prompt_signal_scales` in `configs/base.yaml`; sie verändern weder Rohscores noch deren Cache. MiniCheck und AlignScore werden mit `0=not supported, 1=supported` beschriftet, Entity-Präsenz mit Match-Anteil und Cosinusähnlichkeit mit `-1 to 1`. QAFactEval wird für den Prompt mit `clip(score / 5, 0, 1)` auf 0–1 skaliert. Grundlage ist die 1–5-Skala des LERC-Modells mit der zusätzlichen QAFactEval-Nullwertung für unbeantwortbare Fragen. Die festen Eingangsgrenzen 0 und 5 stehen unter `prompt_score_normalization`; sie werden nicht aus den 1.000 Testbeispielen geschätzt. Der Originalscore bleibt in Cache, Features und Ergebnisdateien erhalten. Metadaten speichern den normierten Promptwert und ein Clipping-Flag; die Metriken berichten Ausreißerzahl/-anteil und Rohwertminimum/-maximum. Fehlende Werte bleiben null. Der normierte Wert ist keine kalibrierte Wahrscheinlichkeit.

MiniCheck und AlignScore liefern hier Unterstützungsscores; ein niedriger Wert entscheidet nicht allein zwischen `REFUTES` und `NOT ENOUGH INFO`. Diese Unterscheidung muss der Judge anhand der Quelle und aller verfügbaren Hinweise treffen.

**AlignScore-Umgebung:** Python 3.10/3.11 zusätzlich zur Hauptumgebung verwenden. Das Skript prüft den festgelegten Git-Commit:

```bash
python scripts/setup_workers.py alignscore
python3.11 -m venv .venvs/alignscore
.venvs/alignscore/bin/python -m pip install -r workers/alignscore-requirements.txt
```

**QAFactEval-Umgebung:** Auf dem Cluster läuft der alte AllenNLP/Torch-Stack nativ in `.venvs/qafacteval` unter Python 3.8. Für die lokale Ausführung steht alternativ Docker bereit. Die ursprünglichen Modellartefakte werden geladen und mit Prüfsummen protokolliert; der benötigte BART-Basischeckpoint kommt aus einer festgelegten Hugging-Face-Revision:

```bash
python -m pip install -e '.[workers]'
python scripts/setup_workers.py qafacteval --models
docker build --platform linux/amd64 -f workers/Dockerfile.qafacteval -t factcheck-qafacteval:legacy .
```

Auf Apple Silicon wird dieser alte Linux/amd64-Container emuliert. Alle Umgebungen vor dem realen Piloten fertig installieren, damit sich die protokollierten Paketversionen zwischen den Bedingungen nicht ändern. Der tatsächliche Stand der Prüfungen mit Originalgewichten ist in [docs/validation.md](docs/validation.md) dokumentiert.

## JSON und Evaluation

Das erwartete Ausgabeformat ist beispielsweise:

```json
{"label":"SUPPORTS","explanation":"The source explicitly establishes the claim.","evidence_ids":["source"]}
```

Alle drei Schlüssel sind erforderlich. `explanation` darf eine Zeichenkette oder `null` sein; `evidence_ids` muss eine Liste gültiger Source-IDs sein und darf leer sein. Zusätzliche Schlüssel, unbekannte Labels und erfundene Source-IDs verletzen das Schema. Das maschinenlesbare Schema liegt in `prompts/judge.schema.json` und wird jedem Evaluationslauf beigefügt.

Die JSON-Ausgabe wird ausschließlich per Prompt angefordert. **Keine eingeschränkte JSON-Decodierung und keine nachträgliche Reparatur:** Markdown-Zäune, Thinking-Tags, doppelte Schlüssel und NaN gelten als Formatfehler.

- `json_valid_rate`: Anteil strikt parsebarer JSON-Ausgaben, auch wenn sie das geforderte Schema noch verletzen.
- `schema_valid_rate`: Anteil der Ausgaben mit sämtlichen erforderlichen Feldern, korrekten Typen, gültigem Label und gültigen Source-IDs.
- `coverage`: Anteil vollständig abgeschlossener, gültiger Judge-Ausgaben; ein wegen des Tokenlimits abgebrochener Text bleibt ein Fehler.
- `accuracy`, `macro_f1`, `balanced_accuracy`, Kennzahlen je Klasse und Konfusionsmatrix über **alle 1.000 Beispiele**, einschließlich Fehlern ungültiger Ausgaben.
- `accuracy_on_valid_outputs`: zusätzliche Diagnose nur für erfolgreich ausgewertete Ausgaben; ersetzt nicht die primäre Accuracy.
- `false_accept_rate`: Anteil der REFUTES-/NEI-Referenzen, die fälschlich als SUPPORTS akzeptiert werden. Ausgabeabdeckung immer mitbetrachten.
- Gepaarte Differenzen J0 → JE mit Bootstrap-Konfidenzintervallen über Wikipedia-Artikelgruppen.

## Ergebnisse und Nachvollziehbarkeit

Im übergeordneten Pilotlauf liegen:

```text
pilot_state.json           Fortschritt, Wiederaufnahmepfade und Zeiten je Phase
predictions.jsonl          nach Abschluss 2.000 Datensätze: 1.000 J0 + 1.000 JE
metrics.json               Format- und Klassifikationsmetriken je Bedingung
comparison.json            gepaarte Differenzen einschließlich Konfidenzintervallen
features_snapshot/         festgehaltene Signale für die zweite Bedingung
manifest.json              Konfiguration, Code, Daten-/Modellversionen, Pakete, Hardware
pilot_manifest.json        Auswahl aller 1.000 IDs mit Originalklassen und Eingabeprüfsummen
source_snapshot/           Kopie der verwendeten eigenen Implementierung und Konfigurationen
```

Die beiden in `pilot_state.json` genannten Judge-Läufe speichern eigene SQLite-Ergebnisse, JSONL-Exporte, Rohantworten, Formatflags, Goldlabel, Vorhersage, Verifier-Ausgaben, Laufzeiten und Tokenzahlen. SQLite-Transaktionen erhalten bereits abgeschlossene Beispiele auch bei einem harten Prozessabbruch. Normale Unterbrechungen exportieren zusätzlich die bis dahin vorhandenen JSONL-Ergebnisse.

Alte Datensatzadapter und alte Experimentprofile wurden entfernt. Das Projekt verwendet ausschließlich VitaminC. Die getrennten SFT-/DPO-Komponenten bleiben für spätere Experimente erhalten; ein Trainingsversuch mit der aktuellen reinen Pilotaufteilung wird vor dem Laden von Modellgewichten abgewiesen.

Weitere methodische Festlegungen: [docs/methodology.md](docs/methodology.md). Technischer Prüfstand: [docs/validation.md](docs/validation.md).
