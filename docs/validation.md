# Technischer Prüfstand des VitaminC-Piloten

Stand: 30. November 2026. Dieser Bericht trennt Implementierungs- und Bereitschaftsprüfungen von den empirischen Ergebnissen des 1.000er-Piloten. Die historischen Abschnitte dokumentieren frühere Prüfstände.

**J0-Ergebnis vom 30.11.2026:** Slurm `1092024` ist COMPLETED mit Exitcode 0:0 und 57:15 Minuten Gesamtlaufzeit. Das Abschlussmanifest bestätigt 1.000 erwartete und 1.000 gespeicherte Vorhersagen. Accuracy 0,772 (772/1.000), Macro-F1 0,7406168910, Balanced Accuracy 0,7291010610, JSON-/Schema-Gültigkeit 998/1.000. F1 je Klasse: SUPPORTS 0,835907; REFUTES 0,738056; NOT ENOUGH INFO 0,647887. Zwei Antworten scheitern am strikten JSON-Parser wegen ungültiger Steuerzeichen bei 70 beziehungsweise 92 Ausgabetokens; sie werden nicht repariert und zählen als Fehler. Mean Judge-Zeit 3,396 Sekunden pro Beispiel. Diese Werte betreffen die festgelegten 1.000 Pilotfälle, keine abschließende Generalisierungsevaluation. Rohantworten, SQLite, Metriken und Herkunftsmanifeste wurden lokal nach `artifacts/pilot_launch/20261129T223512Z/J0_completed/` kopiert.

**QA-Wiederaufnahme:** Entities ist mit 1.000/1.000 Fällen abgeschlossen. Die 8-GiB-Zuteilung der QA-Tasks war nicht ausreichend. Sechs QA-Tasks von `1092032` scheiterten mit OUT_OF_MEMORY; zwei noch laufende QA-Tasks wurden kontrolliert beendet, ihre Cache-Dateien konsistent gesichert. Die Sicherungen enthalten zusammen 40 abgeschlossene QA-Signale. Ein erster RAM-Retry `1092047` scheiterte vor Modellinitialisierung am falschen Slurm-Einreichungsverzeichnis; dieses wurde beim erneuten Einreichen korrigiert. **Array `1092055`** führt dieselben acht QA-Shards mit je **24 GiB RAM, zwei CPUs und höchstens acht gleichzeitigen Aufgaben** aus. Der wissenschaftliche Experimentcode und die Konfiguration bleiben unverändert. Alle J0-Dateien und das Entity-Receipt wurden vor/nach der Wiederaufnahme per SHA-256 identisch bestätigt. Die ursprünglichen QA-Cachedateien bleiben an ihren bisherigen Stellen; Wiederverwendung setzt weiterhin passende Identitäten voraus. Belege und SQLite-Sicherungen stehen unter `artifacts/pilot_launch/20261129T223512Z/qa_memory_retry_20261129T235552863914Z.json` beziehungsweise `qa_retry_backups/`. JE wurde von fehlgeschlagenen Abhängigkeiten auf `afterok:1092025:1092055` umgestellt und wartet wieder regulär auf Dependency.

Scheduleraktualisierung 30.11.2026, 00:35 Uhr (Europe/Berlin): `1092032` wurde auf Nutzerwunsch von vier auf neun gleichzeitig erlaubte CPU-Aufgaben angehoben. Zusatzbedarf: zehn CPUs und 40 GiB RAM; zum Entscheidungszeitpunkt 50 nicht zugeteilte CPUs und 377.844 MiB nicht zugeteilter RAM. Zusätzlich wurden die physischen `FreeMem`-Werte pro Knoten berücksichtigt; konservativ passten zwölf weitere Aufgaben mit je zwei CPUs und 8 GiB. Ausschließlich der Array-Throttle wurde geändert. Unveränderte J0-Startzeit, Neustartzähler, Ressourcen und Kommando sowie die unveränderte Elternmanifest-Prüfsumme sind im Beleg `artifacts/pilot_launch/20261129T223512Z/cpu_throttle_update_20261129T233539Z.json` gespeichert. Modellcode, Bibliotheken und Experimenteinstellungen wurden nicht verändert; daher war kein erneuter Modell- oder Regressionstest erforderlich.

Aktualisierung 30.11.2026: **92 lokale Tests bestanden** (22,07 Sekunden) und **92 Cluster-Tests bestanden** (66,51 Sekunden, Slurm `1092031`, COMPLETED 0:0). Die fünf neuen Testfälle prüfen CPU-Signalberechnung bei unvollständigem J0, bytegleich erhaltene J0-Dateien, unveränderte ursprüngliche Eingabe-/Quellcode-/Modellidentitätsprüfungen, Wiederaufnahme ohne erneute CPU-Berechnung und die anschließende Zusammenführung mit dem ursprünglichen Pilotcode.

Das separat versionierte `operations/`-Modul ergänzt ausschließlich Ablaufsteuerung. Kein Pfad aus der eingefrorenen Experimentquellenliste wurde verändert oder hinzugefügt. Am 30.11.2026 um 00:23 Uhr wurde das wartende Array `1092026` durch CPU-Array `1092032` ersetzt (Entities-Aufgabe 0, acht QA-Aufgaben 1–8; höchstens vier gleichzeitig). J0 `1092024` läuft ununterbrochen weiter. Eine konsistente SQLite-Sicherung erfasste 581 bestehende Vorhersagen; nach der Umschaltung waren sämtliche Zeilen unverändert vorhanden und die Anzahl war auf 582 gestiegen. Das ursprüngliche Elternmanifest blieb unverändert. Nachweis: `artifacts/pilot_launch/20261129T223512Z/parallel_cpu_activation_20261129T232307259517Z.json` mit Sicherungspfad, Einzelzeilen-Prüfsummen, Aktionen und Vorher-/Nachher-Slurm-Abhängigkeiten. Die ursprünglichen 87-Tests-Angaben und initialen Startbedingungen unten sind historische Stände.

Die aktualisierte Testsuite umfasst **87 lokal bestandene Tests** (16,69 Sekunden) und **87 auf dem Cluster bestandene Tests** (56,06 Sekunden; Slurm-Auftrag `1092022`, COMPLETED, Exitcode 0:0). Die neun neuen Fälle prüfen Verifier-Shards, Wiederaufnahme, unvollständige und manipulierte Teilergebnisse sowie explizit protokollierte Hardwareübergaben bei unveränderten Software-/Methodenidentitäten. Die vorherige Konfliktanalyse-Suite hatte 78 Tests (Clusterauftrag `1092019`, 43,08 Sekunden). Statische Prüfung mit Ruff und Syntaxprüfung der Slurm-Startskripte bestanden. Lokale Hauptumgebung: Python 3.12.9, PyTorch 2.15.0, Transformers 5.24.1 und PEFT 0.22.0; vollständige Versionsliste in `requirements-tested.txt`. Die tatsächlichen Clusterumgebungen sind separat unter `artifacts/cluster/` eingefroren.

Der 1.000er-Pilot mit 1.024 neuen Ausgabetokens je Judge-Bedingung wurde am 29.11.2026 um 23:35 Uhr (Europe/Berlin) eingereicht: J0 `1092024`, danach parallel fünf GPU-/Hilfssignale `1092025` und QA-Array `1092026` (acht Teile, höchstens vier gleichzeitig), anschließend JE `1092027`. Erster bestätigter Zustand: J0 PENDING (Priority), Folgestufen PENDING (Dependency). Die Einreichung ist in `artifacts/pilot_launch/20261129T223512Z/submission.json` dokumentiert. Die folgenden historischen Abschnitte beschreiben die vorherigen zehn Entwicklungsfälle, keine Ergebnisse dieses neu eingereichten Piloten. Der nicht mehr benötigte eigene GPU-Probeauftrag `1092023` wurde vor Ausführung zurückgezogen, da alle zwölf minor-GPUs belegt waren; es wird kein erfolgreicher minor-GPU-Modelltest behauptet.

Gegen 23:50 Uhr wurde der tatsächliche J0-Start auf `worker-6` bestätigt. Ein aktueller RTX-4090-Test auf `worker-8` (`1092028`) scheiterte mit `No devices were found` (FAILED, 6:0). Auf den freien A6000-GPUs war der zuteilbare Host-RAM der Engpass für die ursprünglichen 24 GiB. Der separate Speicher-Probeauftrag `1092029` auf `worker-6` wurde mit 8 GiB Host-RAM erfolgreich abgeschlossen (COMPLETED, 0:0, 81 Sekunden). Qwen erzeugte auf demselben bekannten Entwicklungsfall J0 (64 Tokens, vollständig) und JE (1.024 Tokens, abgeschnitten). Der Prozess meldete einen historischen RSS-Spitzenwert von 9.445 GiB einschließlich gemappter Seiten; Slurms periodische Messung erfasste 1.377 GiB. Beide Messarten und die erfolgreiche Zuteilung sind dokumentiert; es wird daraus keine allgemeine obere Speichergrenze für alle Eingaben abgeleitet. Ausschließlich J0 und JE wurden per Slurm von 24 auf 10 GiB angefordertem Host-RAM reduziert. Der Verifier-Auftrag behält 24 GiB. Nachweise: `artifacts/cluster/alternative-gpu-1092028.log`, `judge-memory-probe-1092029.log`, `judge-memory-probe-1092029.json` und `artifacts/pilot_launch/20261129T223512Z/resource_update_1092029.json`. Der Laufquellcode sowie Modell-, Daten- und Generierungseinstellungen bleiben unverändert.

Die Erweiterung wurde am 29.11.2026 über die vom Nutzer ermittelte Uni-IP per Git-Bundle übertragen und als Fast-Forward auf Commit `26c97aa7a571938c332fa30fab43eb92953ef9b4` unter `/nfs/data8/fuchs/FactCheck` eingespielt. Slurm-Auftrag `1092019` wurde auf `worker-minor-4`, Partition `minor`, QoS `minor_student_prio`, mit zwei CPUs und 8 GB RAM ohne GPU erfolgreich abgeschlossen: **COMPLETED, Exitcode 0:0, Gesamtlaufzeit 51 Sekunden**, am 29.11.2026 von 22:29:57 bis 22:30:48 Uhr (Europe/Berlin). Er führte die Testsuite und anschließend `check_readiness.py --config configs/cluster.yaml --conflicts` aus. Nach dem vorübergehenden SSH-Abbruch wurden Abschlussstatus und Protokolle erneut abgerufen. Der 1.000er-Pilot und erneute Inferenzläufe der sechs Verifier beziehungsweise des Qwen-Judges wurden nicht gestartet; die Konfliktanalyse verarbeitet deren gespeicherte Originalausgaben. Protokolle: `artifacts/cluster/conflicts-validation-1092019.log`, `unit-tests-conflicts-1092019.log` und `conflicts-offline-1092019.log` im selben Verzeichnis. Die kleine Softwaretestsuite enthält weiterhin die unten beschriebenen technischen Modelltests mit winzigen Modellen.

Die Cluster-Konfliktanalyse bestätigt die lokale Nachauswertung: 4/10 gegensätzliche MiniCheck-/AlignScore-Entscheidungen, außerhalb der Unsicherheitsbereiche 3/9. Ihre Originalberichte liegen auf dem Cluster unter `artifacts/readiness/conflict_analysis/`; eine separate lokale Sicherung steht unter `artifacts/cluster/conflicts-1092019/conflict_analysis/`. Die zehn Fälle bleiben eine technische Entwicklungsstichprobe.

- Die offizielle VitaminC-Testdatei wurde heruntergeladen und gegen ihre festgelegte SHA-256-Prüfsumme verifiziert.
- Der neue Pilot wurde mit 1.000 realen Beispielen aufbereitet: 500 SUPPORTS, 299 REFUTES, 201 NOT ENOUGH INFO; 323 vollständige Kontrastfälle aus 256 Artikeln. Alle 1.000 Eingabepaare sind verschieden. Trainings-/Validierungsdateien und eine zusätzliche finale Testauswahl sind leer.
- Automatisierte Prüfungen decken die drei nativen Labels, striktes JSON ohne Reparatur, vollständige Schemaeinhaltung, getrennte Format-/Klassifikationsmetriken und fehlende Verifier-Scores ab.
- Die kompakte Prompt-Schnittstelle wird für alle sechs Verifier geprüft: ausschließlich finaler Score und konfigurierte Skala, keine Beschreibungen oder Zwischenwerte. Native Werte größer als 1, negative Cosinuswerte, echte Nullscores und fehlende Scores bleiben unterscheidbar. Die vollständigen Rohsignale werden nicht verändert; eine Änderung nur der Prompt-Skalen löst keine erneute Verifier-Berechnung aus.
- Ein Integrationstest prüft die Reihenfolge: erst sämtliche J0-Vorhersagen, dann sämtliche Signalberechnungen, anschließend sämtliche JE-Vorhersagen. Beide Bedingungen erhalten dieselben Eingaben. Dieser Test verwendet ausdrücklich kleine synthetische Fixtures.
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
| J0: Claim + Source | 10/10 | 10/10 |
| JE: Claim + Source + sechs Scores | 10/10 | 9/10 |

In JE erreicht `VitaminC:5ee3932cc9e77c0008ccb39f_4` das unverändert konfigurierte Limit von 384 Ausgabetokens. Die lange Erklärung endet mitten in einer JSON-Zeichenkette (`truncated=true`). Die Rohantwort und der Parserfehler sind in `judge_JE.jsonl` erhalten; der Fall wird weder repariert noch ausgeschlossen. Die Formatprüfung des Judges mit Ensemble ist somit **nicht vollständig bestanden**. Das ist ein beobachtetes Modellergebnis bei den aktuellen Einstellungen; alle sechs Verifier-Prüfungen sind bestanden. Das strenge Gesamtskript endet wegen dieses Formatfehlers mit Exitcode 1. Der Pilot erfasst solche Fehler ausdrücklich in seinen Format- und Klassifikationsmetriken.

Berichte, zehn Eingaben, Einzelresultate, tatsächliche Prompts, Paketlisten und Downloadbelege wurden als kleine Dateien nach `artifacts/readiness_cluster/` im lokalen Projekt kopiert. Modellgewichte und Umgebungen liegen weiterhin auf dem Cluster. `readiness_summary.json` fasst die technische Bereitschaft und den getrennt ausgewiesenen Judge-Formatfehler zusammen.

Die Pilotdatei ist unverändert: SHA-256 `5b531ae1a34b23a46cc373529da25dfec640793b6662579d63a86bbc2c977985`. Ein vollständiger 1.000er-Pilot oder großes SFT-/DPO-Training wurde nicht gestartet.

Bei manueller Sichtung fällt das native Beispiel `VitaminC:5ee3949bc9e77c0008cd009b_4` auf: Der Claim nennt „more than 98 cups“, die Evidenz „99 caps“, das Originalreferenzlabel lautet SUPPORTS. Dieser Fall bleibt unverändert in der festgelegten Stichprobe. Die Beobachtung ist ein Hinweis für eine spätere Datenqualitätsprüfung; erfolgreiche technische Verarbeitung bedeutet keine Bestätigung der Richtigkeit jedes Referenzlabels.


## Erweiterung des Piloten um Konfliktanalyse

Die zwölf zusätzlichen Tests prüfen gemeinsame Roh-Supportentscheidungen, Originalklassen, unterschiedliche Nenner bei fehlenden und unklaren Werten, echte Nullscores, gemeinsam falsche Referenzentscheidungen, Artikelgruppen-Bootstrap, deterministische Sichtungsstichproben, Ablehnung von Hilfssignalen als Faktenstimmen, Eingabe-/Referenzzuordnung und Nachauswertung ohne Modellaufruf. Ein weiterer Wiederaufnahmefall unterbricht gezielt nach der gespeicherten Konfliktanalyse; abgeschlossene Judge-/Verifier-Ergebnisse werden beim Fortsetzen nicht erneut berechnet. Die ursprüngliche Zahl von zwei Judge-Läufen und die Eingabe-Allowlist bleiben geprüft.

Die neue Offline-Auswertung wurde auf alle zehn vorhandenen echten Entwicklungsfälle angewandt. Die Originalsignale und tatsächlich verwendeten Prompts wurden gegen die gespeicherten Belege geprüft. Ergebnis MiniCheck/AlignScore: **4/10** gegensätzliche Supportentscheidungen bei Schwelle 0,5; **3/9** nach Ausschluss der geschlossenen Unsicherheitszone 0,45–0,55. Ein Grenzfall wird somit getrennt ausgewiesen. Die unvollständige JE-Antwort bleibt ein Fehler. Ergebnisse unter `artifacts/readiness_cluster/conflict_analysis/`. Diese erneute Analyse hat keine Modelle ausgeführt und den 1.000er-Piloten nicht gestartet.

Die Schwellen und Unsicherheitszonen sind explorative feste Konventionen, nicht aus dem Pilottest optimierte oder kalibrierte Konfidenzen. Der zehnteilige Prüfdatensatz ist klein und klassenstratifiziert. Seine Konfliktrate wird nicht auf VitaminC oder andere Benchmarks verallgemeinert; manuell bestätigte Verifier-Korrektheit wurde damit nicht neu erhoben.

Der Recherche-/Entscheidungsstand steht direkt in der README: begründete Kriterien, 34 dokumentierte Kandidaten plus SAFE aus der Protokollsichtung, größere Entscheidungsmatrix, Datensatzvergleich und Literaturregister. Quellenprotokolle unter `docs/literature/` trennen den historischen Leseumfang, die neue Prüfung von 68 Metadaten-/README-URLs und die sechs technisch getesteten Komponenten. Drei Verlagsabrufe blieben gesperrt. RefChecker ist inzwischen mit der EMNLP-2024-Publikation belegt; die ältere offene Peer-Review-Notiz wurde korrigiert.


## GPU-Verifier: Speichertest am 30.11.2026

`1092025` ist PENDING/Priority ohne offene Abhängigkeit; sämtliche A6000-GPUs sind zugeteilt. RAM unverändert 24 GiB. Der alternative Test `1092066` auf worker-2 endete FAILED/1:0 nach 58 Sekunden: NVIDIA-Treiber zu alt für die bestehende Hauptumgebung, vor jeglicher Modell-/Speichermessung. Die aus diesem Fehlschlag erzeugte Bewertung hat decision=unchanged.

A6000-Test `1092067`: vier GPU-Komponenten nacheinander, zehn echte vorhandene Entwicklungsfälle, eigener Cache, 10 GiB Host-RAM, 15 Minuten. Folgebewertung `1092068`: nur bei vollständig bestandenem Test und nachgewiesener jobbezogener Cgroup-Spitze Reduktion des weiterhin wartenden `1092025` auf 14 GiB; bei Fehler, OOM, fehlendem Bericht oder bereits laufender Produktion keine Änderung. Sicherheitsprüfungen wurden offline mit synthetischen Bewertungsberichten auf Freigabe bei Erfolg sowie Ablehnung bei OOM, fehlendem Bericht und bereits laufendem Job geprüft; dabei wurden keine Cluster-Kommandos ausgeführt. Diese Logiktests sind kein tatsächlicher Modell-Speichertest.

Zum Dokumentationszeitpunkt sind Test und nachgelagerte Bewertung noch nicht ausgeführt. Der eingefrorene Experimentcode, Konfigurationen, Modellumgebungen, J0-Ergebnisse und laufende QA-Worker werden durch diese zusätzlichen Ablaufdateien nicht geändert.


## Alle GPU-Typen geprüft und Speichertest geöffnet

Slurm-Inventar 30.11.2026: major 55 GPUs, davon eine Quadro RTX 8000 und eine RTX 4090 frei sowie zwei Blackwell-GPUs auf einem ausgefallenen Knoten; minor 12 GPUs sämtlich belegt. Test 1092069 auf der freien 4090: nvidia-smi erfolgreich, Treiber 580.178.04, Hauptumgebung torch 2.15.0+cu132, CUDA-Initialisierung mit unknown error fehlgeschlagen; FAILED/1:0 nach 31 Sekunden. Dies ist kein bestandener Modell- oder Speichertest.

1092067 bleibt derselbe Testjob, jetzt mit generischer GPU und Ausschluss worker-[1-2,8,10] auf major. Zulässige Knoten: worker-3,4,5,6,7,9 (36 GPUs). Produktionsjob 1092025 unverändert 24 GiB/A6000. Der aktualisierte nachgelagerte Bewerter darf erst nach vollständigem Erfolg samt jobbezogener Speicherspitze auf 14 GiB und den tatsächlich getesteten Typ/Knoten umstellen. Jeweilige Hardwareidentitäten bleiben gespeichert; es wurden keine eingefrorenen Quelldateien, Modelle oder Umgebungen verändert.

Zusätzliche Freigabegates wurden offline geprüft: A100/zugehöriger Knoten zulässig, OOM, fehlender Bericht, bereits laufende Produktion, unbekannter Knoten und falscher Gerätename abgelehnt. Ein GPU-Kandidat ist dadurch noch nicht technisch verifiziert.

Die anschließende Geräte-/Umgebungsdiagnose 1092070 konnte ebenfalls in beiden bestehenden PyTorch-Umgebungen keine CUDA-Operation ausführen. Slurm COMPLETED/0:0 bezeichnet hier die erfolgreich gesammelten Diagnoseinformationen, nicht einen erfolgreichen GPU-Test. Die Ursache bleibt offen; keine Änderung an Treibern, Paketen oder Modellumgebungen.


## CPU-Fortsetzung und serverseitige Deadline

CPU-Modelltest 1092071: eigene 48-GiB-/8-CPU-Zuteilung, keine GPU, BF16 für Hauptmodelle wie zuvor effektiv auf A6000. Qwen, MiniCheck und AlignScore waren beim Einrichten der Umschaltaufträge bereits erfolgreich, RefChecker/Similarity noch im Test; ein voller Erfolg wird erst durch den endgültigen JSON-Bericht belegt.

Metadaten-/Sicherheitstest 1092072 bestanden: Originalkonfiguration versus volle CPU-/Judge-CPU-Konfiguration methodisch äquivalent bis auf Geräte/Präzisionsangabe/Laufname; Seed-/Promptänderungen werden abgelehnt. Reale vorhandene Entity- und QA-Teile lassen sich mit unveränderter Produzentenidentität, Prüfsummen und explizitem Herkunftsbeleg transportieren. Falsche Benutzer-ID, Jobname und Startkommando werden abgelehnt. Keine echten Jobs wurden in diesem Test beendet.

Serverseitige Umschaltaufträge 1092073 (02:25) und 1092074 (02:40), Europe/Berlin, reguläre minor-QoS ohne GPU. Vor einer CPU-Aktivierung ist der abgeschlossene CPU-Modelltest erforderlich. Ausschließlich bekannte eigene noch wartende GPU-Aufträge werden mit zusätzlichem Pending-Filter storniert. CPU-Fortsetzung erhält eigenen Lauf; originale J0-Ausgaben und QA-Ergebnisse bleiben erhalten. Der Hardwareunterschied GPU-J0/CPU-JE wird ausdrücklich protokolliert.

Der CPU-Modelltest 1092071 ist inzwischen COMPLETED/0:0 nach 12:14 Minuten: ein Qwen-Beispiel (78 Ausgabetokens), jeweils zwei MiniCheck-/AlignScore-/RefChecker-/Similarity-Beispiele vollständig verarbeitet. Slurm MaxRSS 34.359.776 KiB (rund 32,77 GiB), Prozess-ru_maxrss 17.919.612 KiB (rund 17,09 GiB); unterschiedliche Messbereiche. RefChecker-Produktion erhält weiterhin 48 GiB. Wiederholte Schutz-/Transportvalidierung 1092075: COMPLETED/0:0. Beide RefChecker-Array-Indizes und die Weitergabe ohne Array wurden zusätzlich ohne Modellaufruf geprüft.

Vier zusätzliche Tests der gesamten Umschaltsteuerung mit simulierten Slurm-Antworten bestanden: vollständige CPU-Kette mit korrekten Abhängigkeiten/Array; laufender GPU-Produzent bleibt erhalten; bereits laufender GPU-Judge verhindert doppelte CPU-Kette; ein zwischen Prüfung und Stornierung gestarteter GPU-Produzent wird durch Pending-Filter erhalten. Alle Stornierungen waren auf bekannte eigene IDs und PENDING begrenzt; es wurden keine echten Schedulerbefehle ausgeführt. Reproduzierbar mit `python3 operations/test_deadline_cpu_switch.py`.


## Echter Scheduler-Zugang und Produktionsstart

Die erste vorgezogene Ausführung von 1092073 scheiterte vor jeder GPU-Stornierung an der auf dem Rechenknoten nicht lesbaren Standard-Slurm-Konfiguration. Dieser Fehler widerlegt eine vollständig geprüfte Übergabe durch die früheren Modell-/Mocktests allein. Behoben über eine private, aus sichtbaren Controller-/Accounting-Parametern erzeugte Clientkonfiguration (0600) und SLURM_CONF im Dispatcher. Echter Test 1092084: scontrol vom Compute-Knoten erfolgreich, eigener Folgejob 1092085 eingereicht; keine Stornierungen.

Korrigierte Umschaltung um 02:20 abgeschlossen: MiniCheck 1092086, AlignScore 1092087, Similarity 1092088, RefChecker-Array 1092089, JE 1092090. Similarity bereits 1.000/1.000, COMPLETED/0:0. Beide RefChecker-Teile und AlignScore spätestens 02:25:32 RUNNING; ausschließlich CPU, ein eigener major-Job (Teil 1), übrige minor. AlignScore mit 24 GiB auf einem von QA freigegebenen Zweierplatz; Teil 0 beim Umplatzieren von Teil 1 unverändert. Bestehende 75 AlignScore-Cacheeinträge gesichert; Modelle, Eingaben, Profile und eingefrorene Experimentquellen unverändert. JE wartet korrekt auf QA, MiniCheck, AlignScore und das gesamte RefChecker-Array; die abgeschlossene Similarity-Abhängigkeit wurde von Slurm bereits aufgelöst.

Abschlussaudit `overnight_start_audit_20261130.json`: sämtliche 14 Prüfungen bestanden, darunter tatsächliche Startzeiten aller fünf CPU-Produzenten vor 03:00, gespeicherte echte Scores auch beider RefChecker-Teile, Similarity vollständig 1.000/1.000, korrekte CPU-JE-Abhängigkeiten, erhaltenes QA-Array, unveränderte J0-/Pilot-/Entity-Hashes und eingefrorener Quellcode. Der volle Pilot und JE sind damit noch nicht abgeschlossen.


## Verlustfreie GPU-Fortsetzung am 30.11.2026

Job 1092127: tatsächlich nutzbare RTX A6000 auf worker-5, major/major_student, vier CPUs, 7 GiB Host-RAM. Vorgelagerte Prüfung der ursprünglichen strengen Feature-Ladeschnittstelle mit Replay-Deskriptor: Job 1092123 bestanden; sechs Erhaltungs-/Abweisungstests bestanden. Der GPU-Modelltest im Produktionsauftrag bestand CUDA/BF16, zwei echte RefChecker-Eingaben sowie einen echten JE-Prompt einschließlich gültiger JSON-Ausgabe. Rund 14,31 GiB belegter GPU-Tensorspeicher und 6,98 GiB historischer Prozess-RSS; keine separate Cgroup-Spitze ausgewiesen.

Danach 697 gespeicherte CPU-RefChecker-Ergebnisse unverändert gesichert und übernommen, ausschließlich die 303 fehlenden Eingaben auf GPU ergänzt. Alle übrigen fünf Signaldateien vollständig übernommen. Der zusätzliche GPU-Vergleich eines bereits auf CPU fertigen Beispiels bleibt ausschließlich diagnostisch. Die vollständige Featurekopie wurde mit dem unveränderten strengen Loader geprüft; erst danach wurden eigene gehaltene CPU-RefChecker und der noch wartende CPU-JE beendet. J0 und sämtliche ursprünglichen Ergebnis-/Cachedateien bleiben erhalten.

Unabhängige Metadaten-/Payloadprüfung um 10:23:37 UTC: `gpu_resume_20261130/preservation_audit.json`, sämtliche 15 Prüfungen bestanden. Nachgewiesen sind exakte Eingabe-IDs/-Hashes, alle 697 ursprünglichen CPU-Payloads, alle 303 tatsächlichen GPU-Produktionspayloads, sämtliche 5.000 übrigen Signalpayloads, ursprüngliche J0-Prüfsummen, Produzentenregister/Features und unveränderter eingefrorener Experimentcode. Feature-SHA256: `30511fb103980b1bd09c32c07557819464b02c73841663501e23c809147b1da1`.

JE läuft bereits auf GPU im selben Auftrag; 82 SQLite-Vorhersagen zum Auditzeitpunkt, kein vollständiger JE-Abschluss behauptet. Judge-Revision, BF16, Prompt, Seed, VitaminC-Stichprobe und 1.024-Tokens-Budget unverändert. Fortsetzungs-/JE-Pfade und Belege stehen in README.md.
