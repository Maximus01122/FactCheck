# Technischer Prüfstand des VitaminC-Piloten

Stand: 29. November 2026. Dieser Bericht beschreibt Implementierungsprüfungen, keine empirischen Qualitätswerte der großen Modelle.

Die aktualisierte Testsuite umfasst **78 lokal bestandene Tests** (letzter Lauf: 10,63 Sekunden). Der zuvor geprüfte Clusterstand umfasst 66 Tests in 42,68 Sekunden (`unit-tests-cluster-66.log`); die zwölf neuen Konflikt-/Integrationsprüfungen wurden bisher lokal ausgeführt. Statische Prüfung mit Ruff bestanden. Lokale Hauptumgebung: Python 3.12.9, PyTorch 2.15.0, Transformers 5.24.1 und PEFT 0.22.0; vollständige Versionsliste in `requirements-tested.txt`. Die tatsächlichen Clusterumgebungen sind separat unter `artifacts/cluster/` eingefroren.

Die Erweiterung wurde am 29.11.2026 über die vom Nutzer ermittelte Uni-IP per Git-Bundle übertragen und als Fast-Forward auf Commit `26c97aa7a571938c332fa30fab43eb92953ef9b4` unter `/nfs/data8/fuchs/FactCheck` eingespielt. Slurm-Auftrag `1092019` führt auf `minor` mit `minor_student_prio`, zwei CPUs und 8 GB RAM ohne GPU die Testsuite und anschließend `check_readiness.py --config configs/cluster.yaml --conflicts` aus. Es werden weder der 1.000er-Pilot noch neue Modellinferenz gestartet. Zuletzt bestätigt war der Status PENDING (Priority); danach brach die SSH-Verbindung ab. Der Abschlussstatus und die neuen Clusterergebnisse sind noch nicht bestätigt. Erwartete Protokolle: `artifacts/cluster/conflicts-validation-1092019.log`, `unit-tests-conflicts-1092019.log` und `conflicts-offline-1092019.log` im selben Verzeichnis.

- Die offizielle VitaminC-Testdatei wurde heruntergeladen und gegen ihre festgelegte SHA-256-Prüfsumme verifiziert.
- Der neue Pilot wurde mit 1.000 realen Beispielen aufbereitet: 500 SUPPORTS, 299 REFUTES, 201 NOT ENOUGH INFO; 323 vollständige Kontrastfälle aus 256 Artikeln. Alle 1.000 Eingabepaare sind verschieden. Trainings-/Validierungsdateien und eine zusätzliche finale Testauswahl sind leer.
- Automatisierte Prüfungen decken die drei nativen Labels, striktes JSON ohne Reparatur, vollständige Schemaeinhaltung, getrennte Format-/Klassifikationsmetriken und fehlende Verifier-Scores ab.
- Die kompakte Prompt-Schnittstelle wird für alle sechs Verifier geprüft: ausschließlich finaler Score und konfigurierte Skala, keine Beschreibungen oder Zwischenwerte. Native Werte größer als 1, negative Cosinuswerte, echte Nullscores und fehlende Scores bleiben unterscheidbar. Die vollständigen Rohsignale werden nicht verändert; eine Änderung nur der Prompt-Skalen löst keine erneute Verifier-Berechnung aus.
- Ein Integrationstest prüft die Reihenfolge: erst sämtliche M0-Vorhersagen, dann sämtliche Signalberechnungen, anschließend sämtliche M2-Vorhersagen. Beide Bedingungen erhalten dieselben Eingaben. Dieser Test verwendet ausdrücklich kleine synthetische Fixtures.
- Ein weiterer Integrationstest unterbricht den ersten Judge-Lauf und setzt den gesamten Piloten ohne Wiederholung bereits abgeschlossener Beispiele fort.
- Gruppenstichprobe, Originalsplit-/Revisionstypfilter, Prüfsummen, Cache-Invalidierung und Schutz gegen Training auf Pilot-Testdaten werden geprüft.
- Die vorhandenen lokalen Modelltests führen weiterhin echtes SFT/DPO und deren Checkpoint-Wiederaufnahme mit sehr kleinen Zufallsmodellen aus. Zusätzlich wird die reale Qwen3.5-Architektur mit kleinem nativen Tokenizer und einem SFT-Schritt geprüft. Diese technischen Tests verwenden keine Pilotbeispiele zum Training.

Nicht ausgeführt: die beiden vollständigen wissenschaftlichen 1.000-Beispiele-Läufe. Die dokumentierten getrennten Umgebungen für AlignScore, Entity-Erkennung und QAFactEval sind auf dem Cluster installiert. Echte Funktionsprüfungen sind separat von den synthetischen Softwaretests dokumentiert. Aus zehn Fällen werden keine wissenschaftlichen Leistungswerte abgeleitet.

Die feste QAFactEval-Promptnormalisierung wird an Nullwerten, fehlenden Werten, Zwischenwerten und beiden Bereichsüberschreitungen geprüft. Ein Evaluationstest kontrolliert gleichzeitig den normierten Judge-Eingang, den unveränderten Rohscore in der Ergebnisdatei und die gespeicherten Transformationsmetadaten. Die Ausreißerstatistik nennt ihren Nenner; reine Promptnormalisierung invalidiert den Verifier-Cache nicht. Diese Prüfungen verwenden synthetische Werte und enthalten keine empirische QAFactEval-Scoreverteilung.

Weitere Regressionstests prüfen den Rollback einer unterbrochenen SQLite-Transaktion, die Isolation der Worker vom temporär bereitgestellten modernen Transformers-Paket, den exakten Abgleich alter AlignScore-Positionspuffer und das Laden des unveränderten QAFactEval-Generierungsarchivs über die AllenNLP-1.1-Archivschnittstelle. Fehlende oder zusätzliche gelernte AlignScore-Parameter werden weiterhin abgewiesen.

## Clusterumgebungen und Gewichte

Arbeitsverzeichnis: `/nfs/data8/fuchs/FactCheck`, Git-Branch `setup/cluster-readiness`. Übertragung per Git-Bundle; keine privaten GitHub-Zugangsdaten auf dem Cluster hinterlegt.

| Umgebung | Python | Wesentliche Pakete | Verwendung |
|---|---|---|---|
| `.venv` | 3.12.16 | PyTorch 2.15.0+cu132, Transformers 5.24.1, PEFT 0.22.0 | Judge, MiniCheck, RefChecker, MiniLM |
| `.venvs/alignscore` | 3.10.22 | PyTorch 2.2.2+cu121, Transformers 4.38.2, spaCy 3.7.5 | AlignScore und Entity-Erkennung |
| `.venvs/qafacteval` | 3.8.20 | PyTorch 1.6.0+cpu, Transformers 3.0.2, AllenNLP 1.1.0, QAEval 0.1.0 | Original-QAFactEval auf CPU |

Alle benötigten Dateien der neun konfigurierten Hugging-Face-Ressourcen sind geladen und mit festen Revisionen und SHA-256-Prüfsummen unter `artifacts/model_receipts/` belegt. Beim AlignScore-Basischeckpoint werden ausschließlich Konfiguration und Tokenizer benötigt; die gelernten Parameter stehen bereits im AlignScore-Checkpoint. Die drei benötigten QAFactEval-Originalartefakte sind durch `artifacts/qafacteval_models/receipt.json` belegt. Der RefChecker-Extractor ist unquantisiert. Die ungenutzten alten LERC-Archive werden nicht benötigt (`use_lerc=False`, LERC-QUIP aktiv).

CUDA wurde durch eine echte Tensoroperation auf einer RTX A6000 mit 48 GB GPU-Speicher geprüft. Qwen verwendet korrekte PyTorch-Referenzkernel; die optionalen Beschleunigungspakete `causal_conv1d` und `flash-linear-attention` fehlen. Die Einrichtung belegt daher Funktionsfähigkeit, keine optimierten Laufzeiten.

## Reale Integrationstestdaten

Alle Komponenten erhalten dieselben **zehn englischen Claim–Source-Paare aus dem offiziellen VitaminC-Entwicklungssplit**, ausschließlich reale Revisionen. Feste Datenrevision `be6febb761b0b2807687e61e0b5282e459df2fa0`, Seed 20261129, zehn verschiedene Wikipedia-Artikel, vier SUPPORTS, drei REFUTES und drei NOT ENOUGH INFO. Wikipedia-Artikel und identische Claim–Source-Eingaben aus dem 1.000er-Piloten sind ausgeschlossen. Goldlabels sind in den Prüfdateien gespeichert, gelangen jedoch nicht in den Judge-Prompt.

Stichproben-SHA-256: `98f796e77935f968cf67e3332c027fac849e59b3553d76be20084cada33674e6`. IDs und Herkunft stehen in `artifacts/readiness/sample_manifest.json`; Claim, Source und Originalreferenz in `examples.jsonl`. Die 1.000 Pilotfälle wurden durch die technische Prüfung nicht verwendet oder verändert.

## Ergebnisse mit echten Modellgewichten

Gesamtprüfung im Slurm-Auftrag `1092004` auf `worker-6`, Code-Commit `09a3aa3`. Alle Komponenten verwenden dieselbe oben festgelegte Stichprobe.

| Komponente | Erfolgreiche Ergebnisse | Fehlende Scores | Technische Fehler |
|---|---:|---:|---:|
| MiniCheck | 10/10 | 0 | 0 |
| AlignScore | 10/10 | 0 | 0 |
| QAFactEval | 10/10 | 0 | 0 |
| RefChecker | 10/10 | 0 | 0 |
| Entity-Präsenz | 10/10 | 0 | 0 |
| Semantische Ähnlichkeit | 10/10 | 0 | 0 |

QAFactEval benötigte auf CPU 506,6 Sekunden für diese Prüfung einschließlich Modellinitialisierung. Native Nullscores wurden als echte 0 gespeichert; für den Prompt bleibt die feste Transformation `clip(raw/5, 0, 1)` aktiv. Erfolgreiche frühere Berechnungen werden nur bei identischer Eingabe-, Code-, Umgebungs- und Modell-Signatur wiederverwendet; die Gesamtlaufzeiten der einzelnen Prüfschritte sind deshalb kein reiner Inferenzbenchmark.

Die kompakte Prompt-Projektion ist für alle zehn Beispiele geprüft: Claim, Source und sechs Einträge mit ausschließlich `score` und `scale`. Keine Goldlabels, Verfahrenserklärungen oder Zwischenrechnungen im Judge-Prompt. Die Rohsignale bleiben vollständig auf der Festplatte erhalten.

| Judge-Bedingung | Generierte Antworten | Strikt gültiges JSON einschließlich Schema |
|---|---:|---:|
| M0: Claim + Source | 10/10 | 10/10 |
| M2: Claim + Source + Verifier-Scores | 10/10 | 9/10 |

In M2 erreicht `VitaminC:5ee3932cc9e77c0008ccb39f_4` das unverändert konfigurierte Limit von 384 Ausgabetokens. Die lange Erklärung endet mitten in einer JSON-Zeichenkette (`truncated=true`). Die Rohantwort und der Parserfehler sind in der gespeicherten Judge-Datei erhalten (Cluster-Stand: `judge_JE.jsonl`; neuere Läufe: `judge_M2.jsonl`); der Fall wird weder repariert noch ausgeschlossen. Die Formatprüfung des Judges mit Ensemble ist somit **nicht vollständig bestanden**. Das ist ein beobachtetes Modellergebnis bei den aktuellen Einstellungen; alle sechs Verifier-Prüfungen sind bestanden. Das strenge Gesamtskript endet wegen dieses Formatfehlers mit Exitcode 1. Der Pilot erfasst solche Fehler ausdrücklich in seinen Format- und Klassifikationsmetriken.

Berichte, zehn Eingaben, Einzelresultate, tatsächliche Prompts, Paketlisten und Downloadbelege wurden als kleine Dateien nach `artifacts/readiness_cluster/` im lokalen Projekt kopiert. Modellgewichte und Umgebungen liegen weiterhin auf dem Cluster. `readiness_summary.json` fasst die technische Bereitschaft und den getrennt ausgewiesenen Judge-Formatfehler zusammen.

Die Pilotdatei ist unverändert: SHA-256 `5b531ae1a34b23a46cc373529da25dfec640793b6662579d63a86bbc2c977985`. Ein vollständiger 1.000er-Pilot oder großes SFT-/DPO-Training wurde nicht gestartet.

Bei manueller Sichtung fällt das native Beispiel `VitaminC:5ee3949bc9e77c0008cd009b_4` auf: Der Claim nennt „more than 98 cups“, die Evidenz „99 caps“, das Originalreferenzlabel lautet SUPPORTS. Dieser Fall bleibt unverändert in der festgelegten Stichprobe. Die Beobachtung ist ein Hinweis für eine spätere Datenqualitätsprüfung; erfolgreiche technische Verarbeitung bedeutet keine Bestätigung der Richtigkeit jedes Referenzlabels.


## Erweiterung des Piloten um Konfliktanalyse

Die zwölf zusätzlichen Tests prüfen gemeinsame Roh-Supportentscheidungen, Originalklassen, unterschiedliche Nenner bei fehlenden und unklaren Werten, echte Nullscores, gemeinsam falsche Referenzentscheidungen, Artikelgruppen-Bootstrap, deterministische Sichtungsstichproben, Ablehnung von Hilfssignalen als Faktenstimmen, Eingabe-/Referenzzuordnung und Nachauswertung ohne Modellaufruf. Ein weiterer Wiederaufnahmefall unterbricht gezielt nach der gespeicherten Konfliktanalyse; abgeschlossene Judge-/Verifier-Ergebnisse werden beim Fortsetzen nicht erneut berechnet. Die ursprüngliche Zahl von zwei Judge-Läufen und die Eingabe-Allowlist bleiben geprüft.

Die neue Offline-Auswertung wurde auf alle zehn vorhandenen echten Entwicklungsfälle angewandt. Die Originalsignale und tatsächlich verwendeten Prompts wurden gegen die gespeicherten Belege geprüft. Ergebnis MiniCheck/AlignScore: **4/10** gegensätzliche Supportentscheidungen bei Schwelle 0,5; **3/9** nach Ausschluss der geschlossenen Unsicherheitszone 0,45–0,55. Ein Grenzfall wird somit getrennt ausgewiesen. Die unvollständige M2-Antwort bleibt ein Fehler. Ergebnisse unter `artifacts/readiness_cluster/conflict_analysis/`. Diese erneute Analyse hat keine Modelle ausgeführt und den 1.000er-Piloten nicht gestartet.

Die Schwellen und Unsicherheitszonen sind explorative feste Konventionen, nicht aus dem Pilottest optimierte oder kalibrierte Konfidenzen. Der zehnteilige Prüfdatensatz ist klein und klassenstratifiziert. Seine Konfliktrate wird nicht auf VitaminC oder andere Benchmarks verallgemeinert; manuell bestätigte Verifier-Korrektheit wurde damit nicht neu erhoben.

Der Recherche-/Entscheidungsstand steht direkt in der README: begründete Kriterien, 34 dokumentierte Kandidaten plus SAFE aus der Protokollsichtung, größere Entscheidungsmatrix, Datensatzvergleich und Literaturregister. Quellenprotokolle unter `docs/literature/` trennen den historischen Leseumfang, die neue Prüfung von 68 Metadaten-/README-URLs und die sechs technisch getesteten Komponenten. Drei Verlagsabrufe blieben gesperrt. RefChecker ist inzwischen mit der EMNLP-2024-Publikation belegt; die ältere offene Peer-Review-Notiz wurde korrigiert.
