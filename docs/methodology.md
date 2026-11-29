# VitaminC-Pilot: methodische Festlegungen

Der aktuelle Untersuchungsgegenstand ist `Claim + Source → Label`. Ein Claim kann mehrere faktische Bestandteile enthalten. Die Quelle ist der tatsächlich bereitgestellte VitaminC-Evidenztext, nicht eine aktuelle Wikipedia-Seite und nicht das Vorwissen des Judges.

## Daten und Stichprobe

Primärquelle: [Schuster, Fisch & Barzilay, NAACL 2021](https://aclanthology.org/2021.naacl-main.52/), [Originalrepository](https://github.com/TalSchuster/VitaminC), [Autorenveröffentlichung auf Hugging Face](https://huggingface.co/datasets/tals/vitaminc).

Verwendet wird `test.jsonl` von `tals/vitaminc`, Revision `be6febb761b0b2807687e61e0b5282e459df2fa0`, SHA-256 `7ad1808dbc30c62e0a1427a53022d0dfaff668a1fde3c4b612a2d266edd753ad`. Die Originaldatei umfasst 55.197 Paare, davon 34.481 mit `revision_type=real`. Ausschließlich diese realen Revisionen bilden den Auswahlpool. „Real“ bezieht sich auf Wikipedia-Revisionen; die Claims sind Teil des gezielt konstruierten VitaminC-Annotationsverfahrens.

Die Stichprobe umfasst genau 1.000 Paare. Der Algorithmus sortiert native `case_id`-Gruppen, mischt die Gruppen mit Seed 20261129 und wählt per deterministischer Subset-Sum-Suche vollständige Gruppen bis zur exakten Zielgröße aus. Kein Kontrastfall wird zur Einhaltung des Budgets abgeschnitten. Das ist eine Stichprobe von Gruppen mit exaktem Zeilenbudget und keine einfache gleichverteilte Zufallsstichprobe einzelner Zeilen. Es erfolgt kein Labelausgleich.

Ergebnis: 323 vollständige Kontrastfälle, 256 Wikipedia-Artikel, 1.000 verschiedene Claim–Source-Eingaben. Labelverteilung: 500 SUPPORTS, 299 REFUTES und 201 NOT ENOUGH INFO. Alle Originalklassen werden unverändert übernommen. Goldlabels und Metadaten bleiben außerhalb der Modelleingaben.

Die Auswahl stammt auf ausdrücklichen Wunsch aus dem offiziellen Testsplit. Sie wird intern `pilot_evaluation` genannt und in jedem Beispiel als `original_split=test` dokumentiert. Sie darf nach Pilotentscheidungen nicht als unberührter finaler Testsatz ausgegeben werden. Aktuell werden keine Trainings-/Validierungsexemplare und keine weitere Testauswahl vorbereitet. Ein späteres Training benötigt getrennte VitaminC-Train-/Dev-Daten und erneute gruppenbasierte Überschneidungsprüfungen.

## Zwei Bedingungen

1. J0: Qwen3.5-4B erhält Claim und Source. Alle 1.000 Fälle werden vollständig abgearbeitet und gespeichert.
2. Danach werden die Signale für sämtliche Fälle berechnet. Erst nach Abschluss dieses Schritts beginnt JE: derselbe Judge erhält dieselben Claim–Source-Paare plus gespeicherte Signale.

Modellrevision, Systemprompt, Ausgabeformat, Thinking-Einstellung und Generierungsparameter bleiben gleich. Standard ist Greedy-Decodierung. Die Signalwerte und ihre Aufbereitung sind die beabsichtigte Variation. Das Modellgewicht des Judges wird im Piloten nicht verändert. Der Pilot untersucht weder SFT noch DPO.

## Verifier

Die festgelegten Verfahren bleiben erhalten: MiniCheck-FT5, AlignScore-large, QAFactEval QA-only/LERC-QUIP, RefChecker mit Mistral-Extraktor und RoBERTa-NLI, Entity-Präsenz und MiniLM-Cosinusähnlichkeit.

- MiniCheck verwendet das originale FT5-Eingabeformat und die originalen Labeltoken 3/209. AlignScore verwendet seine originale Modellklasse und den NLI-Entailmentkopf. Beide erhalten denselben vollständigen Claim und identische Source-Fenster mit 120 Wörtern und 30 Wörtern Überlappung. Das Maximum über Fenster ist eine Projektanpassung, keine exakte Reproduktion des originalen AlignScore-`nli_sp`-Verfahrens.
- Ein niedriger Unterstützungsscore ergibt kein eindeutiges REFUTES-/NEI-Urteil. Diese Differenz wird nicht durch eine künstliche Umbenennung binärer Scores erzeugt.
- QAFactEval verarbeitet den Claim im nativen Summary-Eingabefeld seines QA-Verfahrens. Keine Fragen nach dem Konsistenzfilter bedeutet `missing`. Der originale QUIP-Scorer begrenzt seine Eingabe nativ auf 512 Token. Die CPU-Kompatibilitätsanpassung übersetzt Geräteindex -1 für QUIP in `cpu`.
- RefChecker extrahiert Triplets aus dem Claim mit originalen Prompts. Der Parser verwendet sichere Literal-Auswertung. Die eigene Aggregation kennzeichnet unterstützende und widersprechende Fenster gemeinsam als `mixed_evidence`; das ist eine transparente Abweichung von Originalaggregationen. Extraktionslücken und NLI-Fehler bleiben möglich.
- Entity-Präsenz und Ähnlichkeit sind ergänzende Hinweise. Gleiche Namen und ähnliche Formulierungen beweisen weder Unterstützung noch Widerspruch. DATE-Präsenz ist kein eigenständiger zeitlicher Wahrheitsnachweis.

Primärquellen: [MiniCheck, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/), [AlignScore, ACL 2023](https://aclanthology.org/2023.acl-long.634/), [QAFactEval, NAACL 2022](https://aclanthology.org/2022.naacl-main.187/), [RefChecker / Knowledge-Centric Hallucination Detection, EMNLP 2024](https://aclanthology.org/2024.emnlp-main.395/), [MiniLM-Checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [spaCy-Checkpoint](https://huggingface.co/spacy/en_core_web_lg). Die begutachtete RefChecker-Veröffentlichung ist inzwischen nachgewiesen; die ältere Notiz zu ungeklärtem Preprint-Status ist überholt. Entity-Abgleich bleibt eine von der Literatur motivierte Projekt-Heuristik.

Ein grundlegender Interpretationspunkt bleibt: **AlignScore wurde mit VitaminC trainiert.** Die Verwendung offizieller zurückgehaltener Testdaten ist von einer tatsächlichen Beispielüberschneidung zu unterscheiden, aber VitaminC ist damit kein neuer Aufgabenbereich für jedes Ensemblemitglied. Der Pilot ist kein Nachweis vortrainingsfreier Generalisierung.

## JSON und Metriken

Alle drei Originalklassen sind erlaubt. Erforderliche Ausgabefelder sind `label`, `explanation` und `evidence_ids`. Die Begründung darf null sein, da der Datensatz keine menschlichen Begründungen für ein späteres SFT-Ziel bereitstellt. Aus den drei Klassen werden weder numerische Unterstützungsanteile noch kalibrierte Wahrscheinlichkeiten erfunden.

JSON-Syntax, vollständige Schemaeinhaltung und erfolgreiche Modellverarbeitung werden getrennt gezählt. Es gibt keine Formatkorrektur, kein Entfernen von Markdown/Thinking-Tags und keine erzwungene JSON-Decodierung. Auch eine gültige JSON-Liste oder ein JSON-Objekt mit fehlenden Schlüsseln verletzt das verlangte Schema. Doppelte Schlüssel und nicht standardkonforme NaN-Konstanten werden abgewiesen.

Primäre Accuracy, F1 und Recall behalten ungültige oder technisch unvollständige Ausgaben als Fehler im Nenner. Macro-F1 verwendet alle drei festgelegten Klassen. Konfusionsmatrizen enthalten eine zusätzliche INVALID-Spalte. Die separat ausgewiesene Accuracy gültiger Ausgaben darf die primäre Accuracy nicht ersetzen. Eine niedrige False-Accept-Rate kann auch bei vielen ungültigen Ausgaben entstehen und muss zusammen mit der Abdeckung interpretiert werden.

Der Vergleich verwendet identische IDs, Originalgoldlabels und Eingabeprüfsummen. Ein gepaartes Bootstrap zieht ganze Wikipedia-Artikelgruppen, weil Kontrastfälle und Claims derselben Quelle voneinander abhängen. Die 95%-Intervalle sind explorativ, ohne Mehrfachvergleichskorrektur. Es werden keine 1.000 unabhängigen Beobachtungen behauptet.

Alle Rohsignale bleiben vollständig gespeichert. Der Prompt enthält je Verifier ausschließlich den finalen aggregierten Score und eine kurze Skalenangabe aus `prompt_signal_scales`. Keine Verfahrensbeschreibungen, Stärken-/Schwächenhinweise, lokalen Labels, Triplets, Anzahlen oder Zwischenstatistiken werden angezeigt. Fehlende Scores erscheinen als null. Die Rohscores bleiben unverändert. Für den an den Judge übergebenen QAFactEval-Endscore wird vorab festgelegt: `clip(score / 5, 0, 1)`. Das QAFactEval-Paper beschreibt den LERC-Antwortscore mit einer 1–5-Ausgangsskala; zusätzlich werden unbeantwortbare Fragen vor der Mittelung mit 0 bewertet (Abschnitt 3.2). Daraus ergibt sich der nominelle Bereich 0–5 des aggregierten QA-Scores. Die unbeschränkte Regressionsausgabe kann diesen Bereich dennoch verlassen. Die Transformation erfolgt auf dem finalen Aggregat, nicht auf den einzelnen QA-Paaren. Clipping verändert in solchen Fällen die Rangordnung an den Rändern durch Gleichstände; Anzahl und Anteil dieser Fälle sowie Rohwertminimum/-maximum werden deshalb protokolliert. Die Parameter werden nicht anhand des Pilot-Tests geschätzt. Dies ist eine fest definierte Skalierung, keine Wahrscheinlichkeitskalibrierung. Die Formel `(score - 1) / 4` wird hier nicht verwendet, weil QAFactEval eine eigenständige Nullwertung enthält. Insbesondere bedeutet der untere Endpunkt eines Unterstützungsscores nicht automatisch Widerspruch. Technische Signalfehler brechen die Standardkonfiguration ab, damit JE nicht unbemerkt ein anderes Ensemble verwendet.


## Ergänzung: natürliche Konfliktanalyse (29.11.2026)

Der Pilot erzeugt zusätzlich `conflict_analysis/summary.json`, `examples.jsonl` und `review_sample.jsonl`. Analysiert werden ausschließlich gespeicherte Originalsignale; der Judge erhält keine Konfliktgruppen oder Goldlabel. Ein erster Signalbericht entsteht vor JE, der gepaarte Judge-Vergleich danach. Die Offline-Nachauswertung ist über `analyze-conflicts --run` möglich und verändert die ursprünglichen Berichte nicht.

Vergleichbar gemacht werden zunächst ausschließlich MiniCheck und AlignScore auf der gemeinsamen Supportprojektion SUPPORTS vs. {REFUTES, NOT ENOUGH INFO}. Die unveränderten Rohwerte werden mit der expliziten explorativen Schwelle 0,5 verglichen. Eine zweite Rate berücksichtigt nur Scores außerhalb der geschlossenen Unsicherheitszone 0,45–0,55 beider Modelle. Diese Grenzen sind fest deklarierte Diagnosekonventionen, nicht auf den Pilotdaten optimierte Schwellen oder Konfidenzwahrscheinlichkeiten. QAFactEval-/RefChecker-Scores bleiben gespeichert und im Ensemble; eine vergleichbare Entscheidungsregel für sie wird nicht vorausgesetzt. Entitäts- und Ähnlichkeitssignale sind keine Gegenstimmen.

Jede Rate nennt ihren Nenner. Fehlende/fehlerhafte/nicht vorliegende Scores, null bei Status ok sowie Supportwerte außerhalb 0–1 erhalten keine Entscheidung. Ohne auswertbares Paar bleibt die Rate null. Echte Nullscores bleiben auswertbare Werte. Der Bootstrap zieht ganze Artikelgruppen, nicht unabhängige Zeilen. Gemeinsame Referenzfehler werden getrennt von Uneinigkeit gezählt und setzen alle verglichenen Scores voraus.

Erfasst werden getrennte Datensatz-/Originalklassenbefunde und die Übergänge J0 falsch/ungültig → JE richtig sowie J0 richtig → JE falsch/ungültig. Diese Übergänge messen beobachtete Verbesserung/Verschlechterung, kein kausal nachgewiesenes Vertrauen in einen bestimmten Verifier. Es werden keine synthetischen Scorekorruptionen zur natürlichen Konfliktrate gezählt. Die manuelle Sichtung umfasst bis zu 50 Zufallsfälle und bis zu 50 weitere Konfliktfälle, ohne doppelte IDs; sie ist eine diagnostische angereicherte Stichprobe und ändert keine Goldlabels automatisch.

Das Auswahlprotokoll, die größere Kandidatentabelle, wissenschaftliche Quellen und die Trennung zwischen aktiven Festlegungen und noch nicht implementierten RQ1-/RQ2-Budgets stehen in der [README](../README.md). 34 ursprüngliche Methoden-/Signal-/Kontexteinträge samt Quellen und aktuellen Abrufbefunden liegen unter `docs/literature/`; zusätzlich wird SAFE aus der früheren Protokollsichtung erfasst. Die Tabellen behaupten keine gemeinsame technische Replikation oder vollständige systematische Literaturabdeckung.
