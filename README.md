# FactCheck: Evidence-conditioned judge research

Codebase für die Masterarbeit: **sieben feste Verifier**, **Qwen3.5-4B als Judge** (Prompt-only, später SFT/DPO), Claim–Evidenz-Paare mit Oracle-Source. Experimentdesign und Datensätze: [planning/README.md](planning/README.md). Judge-Ausgabe: dreiklassiges JSON (`SUPPORTS` / `REFUTES` / `NOT ENOUGH INFO`) wie in `prompts/judge.schema.json`.


## Entscheidungen und literaturbasierte Auswahl

Stand: 29.11.2026 (Daten-Split ergänzt 12/2026). Untersucht wird die Unterstützung durch die **bereitgestellte Source**. Externe Webwahrheit und Retrievalqualität sind andere Prüfaufgaben. Das feste **Verifier-Panel umfasst sieben Komponenten** (siehe unten); deren zusätzlicher Nutzen für den Judge ist eine Forschungsfrage und noch kein Ergebnis. Die Methodenfamilien wurden aus den gefundenen Verfahren beschrieben, nicht als Suchfilter vorgegeben.

### Herkunft der Recherche und Stand der Belege

Ausgangspunkt waren das gemeinsam präzisierte Auswahlprotokoll und die vom Nutzer eingebrachten Consensus-Ergebnisse. Der erhaltene [Recherchebeleg vom 28.11.2026](docs/literature/recherche_belege_2026-11-28.json) erfasst **34 Methoden-, Signal- und Kontextkandidaten** mit Originalpaper, Autorenrepository, gelesenen Abschnitten, offenen Fragen und Prüfsummen. Laut diesem Beleg wurden Methoden-/Aufgabenabschnitte und Dokumentation gelesen; das ist keine vollständige Replikation und kein Nachweis, dass der Verfasser der Masterarbeit selbst alle Paper vollständig gelesen hat.

Die [ursprüngliche Protokollfassung](docs/literature/selection_protocol_2026-11-28.md) bleibt als historische Arbeitsfassung erhalten. Sie enthält noch offene Rahmenbedingungen und teilweise ungeprüfte orientierende Literatur. Die nachstehenden Entscheidungen präzisieren diesen Stand für das aktuelle Claim–Source-Experiment (Judge M0–M6, VitaminC-`real`). Behauptete Suchhandlungen eines fremden KI-Systems werden nicht als eigene Datenbanksuchen übernommen. Es wird keine vollständige systematische Literaturabdeckung oder PRISMA-Konformität beansprucht.

Am 29.11.2026 wurden die 34 angegebenen Verlags-/Publikationsseiten und 34 Autoren-READMEs erneut auf Erreichbarkeit und Metadaten geprüft: **65 von 68 Abrufen erfolgreich**, drei Verlagsabrufe mit HTTP 403 offen. [Quellenprüfungsprotokoll](docs/literature/source_checks_2026-11-29.json). Das ist eine Metadaten-/Dokumentationsprüfung, keine erneute vollständige Lektüre aller Paper und kein Ladetest aller Checkpoints. Die sieben konfigurierten Verifier besitzen zusätzlich die dokumentierten echten Modelltests (siehe [docs/validation.md](docs/validation.md)). Gesperrter Abruf bedeutet fehlenden aktuellen Nachweis, nicht Nichtexistenz von Paper oder Code.

**Korrektur des älteren Prüfstands:** RefChecker ist als *Knowledge-Centric Hallucination Detection*, EMNLP 2024, veröffentlicht ([Publikation](https://aclanthology.org/2024.emnlp-main.395/)). Der frühere Hinweis auf ausschließlich ungeklärten Preprint-Status ist damit überholt.

### Kriterien und Begründung

Die Pflichtkriterien P1–P5 sind projektspezifische Anforderungen. C1–C5 fassen die beschreibenden Vergleichsdimensionen des historischen Protokolls für diese Übersicht zusammen; sie ersetzen dessen ursprüngliche V1–V12-Kennungen nicht. Es gibt keine nachträglich erfundene gewichtete Punktzahl oder aus unvergleichbaren Paper-Ergebnissen berechnete Rangliste. Gegenüber dem Arbeitsprotokoll sind Fokus Claim–Source, die drei nominalen Originalklassen und die Clusterumgebung inzwischen konkret festgelegt; die abgestufte Langantwortbewertung bleibt eine spätere Erweiterung.

| Kriterium | Maßstab und Begründung | Konsequenz |
|---|---|---|
| **P1 Aufgabenpassung** | Direkte Verifier beurteilen Claim/Antwort gegen bereitgestellte Evidenz. Teilaspekte dürfen als begründete Hilfssignale beitragen. | Source-Bezug explizit erfassen; Websuche oder Retrievaländerungen benötigen eine separat deklarierte Variante. |
| **P2 Wissenschaftliche Grundlage** | Originalarbeit und nachgewiesene begutachtete Veröffentlichung; bei einfachen Signalen nachvollziehbare Methodenbasis plus konkrete Implementierung. | Preprint allein erfüllt die gesetzte Anforderung nicht. Framework-/Methodenpaper und tatsächlich eingesetzte Variante unterscheiden. |
| **P3 Code und benötigte Gewichte** | Öffentlich beschriebener Anwendungscode; benötigte Checkpoints tatsächlich zugänglich und versionierbar. | Vorliegender Repo-Link ersetzt keinen Gewichts- oder Funktionstest. Unbekannt bleibt offen. |
| **P4 Ausgabesemantik** | Bedeutung, Granularität, Richtung und Skala müssen nachvollziehbar sein; fehlende Werte bleiben null. | Ähnlichkeit, Entitätspräsenz und Support nicht gleichsetzen; Skalierung ist keine Kalibrierung. |
| **P5 Einbindbarkeit** | Benötigte Eingaben sind vorhanden; Ausführung mit dokumentierten Umgebungen/Hardware möglich. | Fehlende Query, Generator-Samples, Goldantworten, APIs oder zusätzliche Suche gesondert prüfen. |
| **C1 Komplementarität und Redundanz** | Unterschiedliche Prüfwege oder Teilaspekte können zusätzliche Information liefern. | Hypothese: QA, Ganzclaim-Prüfung und Triplets ergänzen sich. Erst gemeinsame Fälle und Ablationen belegen Nutzen. |
| **C2 Fehlerprofil und Messbefund** | Welche Fehler werden tatsächlich erkannt? Wie überlappen Fehler mit anderen Verifiern und dem Judge? | Paper-Leistungen gelten für ihre Benchmarks. Keine behauptete Überlegenheit ohne gemeinsamen eigenen Vergleich. |
| **C3 Granularität, Länge, Aggregation** | Lokale Befunde, Fenster, Tokenlimits und Regeln für den Gesamtwert dokumentieren. | Stilles Abschneiden vermeiden; eigene Fenster-/Aggregationsregeln als Abweichung kennzeichnen. Lange Antworten bleiben ein gesondertes Testziel. |
| **C4 Aufwand und Reproduzierbarkeit** | Modellgröße, Umgebungen, Laufzeiten und externe Dienste; Commits und Modellrevisionen festhalten. | Gemessene Einrichtbarkeit stützt die Panelwahl. Laufzeiten mit Cache sind keine reinen Inferenzbenchmarks. |
| **C5 Datenherkunft und Nutzbarkeit** | Verifier-Trainingsdaten vs. Judge-Train/Dev/Test sowie Bedingungen von Code, Gewichten und Daten dokumentieren. | Überschneidung nicht pauschal Kontamination nennen; fehlende Kenntnis bedeutet keine Unabhängigkeit. Keine vollständige Lizenzfreigabe aller Alternativen behaupten. |

Das Ensemble soll mehrere begründete Prüfbeiträge enthalten, muss aber nicht für jeden denkbaren Fehlertyp einen eigenen Detektor besitzen. Ein selbständiger, normalisierter Datums-/Zahlenchecker wurde bisher **nicht implementiert**. Ein DATE-Entity-Match erfüllt diese Aufgabe nicht.

### Vergleich der größeren Kandidatenauswahl

**Lesart:** `D` = dokumentierter Code-/Methodenbefund; `T` = zusätzlich mit echten Gewichten an zehn Entwicklungsfällen technisch geprüft. `Gewichte offen` bedeutet hier: für diesen Auswahlstand nicht neu geladen oder nicht hinreichend nachgewiesen. Es bedeutet nicht, dass keine Gewichte existieren. Die verlinkten Paper/Repos und das Belegregister liefern die Fundstellen. „Zurückgestellt“ bezeichnet eine Scope-/Aufwandsentscheidung; kein unbelegtes Qualitätsurteil. Alle Aussagen zum erwarteten Mehrwert sind Hypothesen.

| Kandidat / Literatur | Code / Gewichte | Familie / Prüfprinzip | Aufgabenbereich / Bezug | Ausgabe / Bedeutung | Zusatzbedarf / technische Einbindung | Entscheidung und ausschlaggebender Grund |
|---|---|---|---|---|---|---|
| [FactCC / FactCCX](https://aclanthology.org/2020.emnlp-main.750/) – EMNLP 2020 | [ja](https://github.com/salesforce/factCC) (D); Gewichte offen / n.a. je Variante | Transformationsbasierter Konsistenzklassifikator | Quelldokument + ein zu prüfender Satz. | Binäres Label; FactCCX zusätzlich Spans | Source + Zieltext; Gewichte/Legacy-Stack nicht neu getestet | Zurückgestellt: direkter Vergleichskandidat; zusätzliche binäre Klassifikation gegenüber dem vorhandenen Kern erst in Ablation rechtfertigen. |
| [SummaC-ZS / SummaC-Conv](https://aclanthology.org/2022.tacl-1.10/) – TACL 2022 | [ja](https://github.com/tingofurro/summac) (D); Gewichte offen / n.a. je Variante | Satzpaar-NLI + Aggregation | Dokument + Zusammenfassung; intern Satzpaare. | Aggregierter Konsistenzscore; Schwelle erforderlich | Satzsegmentierung und NLI; andere Aggregation als unser AlignScore-Adapter | Alternative zu AlignScore: passender Source-Bezug; zunächst kein weiterer NLI-Aggregator ohne gemessenen Zusatznutzen. |
| [AlignScore](https://aclanthology.org/2023.acl-long.634/) – ACL 2023 | [ja](https://github.com/yuh-zha/AlignScore) (D); Gewichte eingerichtet (T) | Multitask-Alignment; im Projekt NLI-Kopf | Kontext + zu prüfender Text. | Supportscore 0–1; kein REFUTES/NEI-Entscheid | HF-Checkpoint + eigener Legacy-Worker; originaler 512-Token-Modellkontext | GEWÄHLT: breiter trainiertes Alignment als zweiter Supportprüfer. Zusatznutzen zu MiniCheck bleibt offen; mit VitaminC trainiert. |
| [FENICE](https://aclanthology.org/2024.findings-acl.841/) – Findings ACL 2024 | [ja](https://github.com/Babelscape/FENICE) (D); Gewichte offen / n.a. je Variante | Claim-Extraktion + Coreferenz + NLI | Dokument + Zusammenfassung. | Claim-Befunde und aggregierter Factuality-Wert | Zusätzliche Extraktions-/Coreferenzkomponenten; Gewichte nicht geladen | Zurückgestellt: plausible Zerlegungsalternative; RefChecker deckt den zunächst gewählten expliziten Zerlegungsweg ab. |
| [QAGS](https://aclanthology.org/2020.acl-main.450/) – ACL 2020 | [ja](https://github.com/W4ngatang/qags) (D); Gewichte offen / n.a. je Variante | Fragegenerierung + QA-Abgleich | Quelldokument + Zusammenfassung. | Aggregierter Antwort-F1; keine Dreiklassenreferenz | Mehrere QA-Komponenten; Artefakte nicht neu geladen | Zurückgestellt: QA-Vergleichskandidat; QAFactEval wegen der publizierten QA-Komponentenstudie und zugänglichen Artefakte zunächst bevorzugt; technisch eingerichtet. |
| [FEQA](https://aclanthology.org/2020.acl-main.454/) – ACL 2020 | [ja](https://github.com/esdurmus/feqa) (D); Gewichte offen / n.a. je Variante | Fragegenerierung + QA-Abgleich | Dokument + Zusammenfassung; Phrasen/Entitäten werden maskiert. | Aggregierter QA-F1 | Source + Zusammenfassung; Modellkomponenten erforderlich | Zurückgestellt: weitere QA-Alternative; QAFactEval zunächst wegen Komponentenstudie und zugänglichen Artefakten gewählt. Keine selbst gemessene Unterlegenheit auf VitaminC. |
| [QAFactEval](https://aclanthology.org/2022.naacl-main.187/) – NAACL 2022 | [ja](https://github.com/salesforce/QAFactEval) (D); Gewichte eingerichtet (T) | QA + Antwortbewertung LERC-QUIP | Quelldokument + Zusammenfassung; automatisch erzeugte Fragen. | Nativer Regressionsscore; Prompt clip(raw/5,0,1) | Mehrere Modelle; isoliertes Python 3.8/Torch 1.6 auf CPU | GEWÄHLT: anderer Prüfweg über Fragen/Antworten. Komponentenstudie im Paper und zugängliche Originalartefakte begründen die QA-Wahl. Hoher eigener Laufzeitaufwand; Komplementarität zu NLI bleibt Hypothese. |
| [Q²](https://aclanthology.org/2021.emnlp-main.619/) – EMNLP 2021 | [ja](https://github.com/orhonovich/q-squared) (D); Gewichte offen / n.a. je Variante | QA + NLI im wissensgestützten Dialog | Antwort + zugehöriger Wissenstext; erzeugte Fragen. | Aggregierter Konsistenzscore | Source + Antwort; QA/NLI-Stack und Dialogaufbereitung | Zurückgestellt: besonders bei späterem Dialogfokus interessant; zunächst vorhandenen QA-Pfad untersuchen. |
| [MQAG (summary → source)](https://aclanthology.org/2023.ijcnlp-main.4/) – IJCNLP-AACL 2023 | [ja](https://github.com/potsawee/mqag0) (D); Gewichte offen / n.a. je Variante | Multiple-Choice-Fragen + Verteilungsvergleich | Quelle + Zusammenfassung; erzeugte Fragen samt Distraktoren. | Variantenabhängige Informationskonsistenz-/Distanzwerte | Frage-/Antwortoptionengenerierung und QA | Zurückgestellt: alternative QA-Operationalisierung; Richtung/Variante und zusätzlicher Aufwand vor Aufnahme festlegen. |
| [FactGraph](https://aclanthology.org/2022.naacl-main.236/) – NAACL 2022 | [ja](https://github.com/amazon-science/fact-graph) (D); Gewichte offen / n.a. je Variante | Semantische Graphen + Klassifikation | Quelltext + zu prüfender Zusammenfassungssatz; AMR-Graphen. | Graphbasierter Factuality-Score | Zusätzlicher semantischer Parser und trainierter Klassifikator | Zurückgestellt: möglicher Strukturbeitrag; Parser-/Modellintegration und Nutzen gegenüber Triplets noch ungeprüft. |
| [SRLScore](https://aclanthology.org/2023.starsem-1.9/) – *SEM 2023 | [ja](https://github.com/heyjing/SRLScore) (D); Gewichte offen / n.a. je Variante | Semantic Role Labeling + Tupelabgleich | Source + Text; partieller Hinweis | Gewichtete Rollenähnlichkeit; partieller Strukturhinweis | AllenNLP-SRL/spaCy; Legacy-Abhängigkeiten | Zurückgestellt: Rollenabgleich ist interessant, aber kein normalisierter Datums-/Zahlenbeweis; zunächst kein weiterer Legacy-Stack. |
| [FineGrainFact](https://aclanthology.org/2023.findings-acl.402/) – Findings ACL 2023 | [ja](https://github.com/kenchan0226/FineGrainedFact) (D); fertiger Checkpoint ungeklärt | SRL + Attention + Fehlerklassifikation | Dokument + Zusammenfassung mit SRL-Frames. | Mehrere Fehlerkategorien und Fakt-Highlights | Code vorhanden; fertiger Gewichtsdownload im Recherchebeleg ungeklärt | OFFEN: Gewichtsverfügbarkeit bzw. eigenes Training klären; nicht als sofort nutzbarer Checkpoint gezählt. |
| [FIZZ](https://aclanthology.org/2024.emnlp-main.3/) – EMNLP 2024 | [ja](https://github.com/plm3332/FIZZ) (D); Gewichte offen / n.a. je Variante | Claim-Zerlegung + NLI-Kontexterweiterung | Dokument + Zusammenfassung. | Lokale Inkonsistenzbefunde und Aggregation | Zusätzliche Zerlegung und iterative Kontextaufbereitung | Zurückgestellt: geeignete Zerlegungsalternative; zusätzliche Pipeline gegenüber RefChecker im Pilot begrenzen. |
| [MiniCheck / Bespoke-MiniCheck-7B](https://aclanthology.org/2024.emnlp-main.499/) – EMNLP 2024; [Bespoke-Modellkarte](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B) | [ja](https://github.com/Liyan06/MiniCheck) (D); neuer 7B-Checkpoint fest versioniert; vollständiger GPU-Test ausstehend | Spezialisierter generativer Dokument–Claim-Prüfer; InternLM2.5-7B | Grounding-Dokument + Satz/Claim im Autoren-Chatprompt. | Supportscore 0–1 aus erstem Yes-Token; keine kalibrierte Dreiklassenwahrscheinlichkeit | Isolierter Transformers-4.43.3-Worker mit unverändertem Modellcode | GEWÄHLT: ersetzt MiniCheck-Flan-T5-Large als größeren direkten Supportprüfer. Zusatznutzen wird empirisch geprüft. |
| [VeriScore](https://aclanthology.org/2024.findings-emnlp.552/) – Findings EMNLP 2024 | [ja](https://github.com/Yixiao-Song/VeriScore) (D); Gewichte offen / n.a. je Variante | Verifizierbare Claims + Retrieval + LLM | Langtext; ursprüngliche Referenz-/Suchpipeline | Claim-Urteile und aggregierte Factuality | Originalpipeline nutzt zusätzliche Suchbelege | Zurückgestellt: Webbelege verändern den festen Source-Bezug; Adapter wäre als eigene Variante zu prüfen. |
| [VeriFastScore](https://aclanthology.org/2025.findings-emnlp.491/) – Findings EMNLP 2025 | [ja](https://github.com/RishanthRajendhran/VeriFastScore) (D); Gewichte offen / n.a. je Variante | Distillierte LLM-Verifikation | Langtext; ursprüngliche Referenz-/Suchpipeline | Zerlegung/Verifikation in einem Modellaufruf | Quellen-/Retrievalpfad und konkreten Checkpoint festlegen | Zurückgestellt: interessante schnelle Alternative; vorhandene offene Verfahren zuerst auf gleichen Fällen evaluieren. |
| [VeriFact](https://aclanthology.org/2025.emnlp-main.905/) – EMNLP 2025 | [ja](https://github.com/launchnlp/VeriFact) (D); Gewichte offen / n.a. je Variante | Verfeinerte Faktenextraktion + Referenzfakten | Langtext; ursprüngliche Referenz-/Suchpipeline | Feingranulare Factuality-Befunde | Mehrstufige Referenz-/Suchpipeline; nicht lokal getestet | Zurückgestellt: Referenzfakten müssten ausschließlich aus der bereitgestellten Source stammen; Adaptionsaufwand offen. |
| [ACUEval](https://aclanthology.org/2024.findings-acl.597/) – Findings ACL 2024 | [ja](https://github.com/meetdavidwan/acueval) (D); Gewichte offen / n.a. je Variante | Atomic Content Units + LLM-Prüfung | Quelldokument + Zusammenfassung; intern extrahierte ACUs. | Yes/No-Token-Scores je Einheit; Mittelwert | Großer StableBeluga-LM; Verifier-Logits erforderlich | Zurückgestellt: passender Source-Bezug, aber weiterer großer LM neben Qwen/Mistral; Ressourcen und Mehrwert nicht belegt. |
| [RefChecker](https://aclanthology.org/2024.emnlp-main.395/) – EMNLP 2024 | [ja](https://github.com/amazon-science/RefChecker) (D); Gewichte eingerichtet (T) | LLM-Tripletextraktion + austauschbarer Checker | Antwort + Referenzkontext; auch noisy/accurate-context-Settings. | Triplet-Labels; im Prompt Anteil gestützter Triplets | Originaler Mistral-7B-Extractor + RoBERTa-NLI, unquantisiert; GPU getestet | GEWÄHLT: explizite relationale Zerlegung ergänzt Whole-Claim-Scores. Extraktionsfehler und eigene Aggregation werden dokumentiert. |
| [AttrScore](https://aclanthology.org/2023.findings-emnlp.307/) – Findings EMNLP 2023 | [ja](https://github.com/OSU-NLP-Group/AttrScore) (D); Gewichte offen / n.a. je Variante | Generative Attributionsklassifikation | Query + Antwort + Referenz. | Attributable / Extrapolatory / Contradictory | Query + Antwort + Referenz; öffentliche T5-Varianten | Alternative: dreiwertige Attribution passt inhaltlich; fehlende Query im aktuellen VitaminC-Setup und zusätzliche Modellvariante zunächst zurückgestellt. |
| [ARES – Answer Faithfulness](https://aclanthology.org/2024.naacl-long.20/) – NAACL 2024 | [ja](https://github.com/stanford-futuredata/ARES) (D); Gewichte offen / n.a. je Variante | Spezialisierte RAG-Klassifikatoren | Query + Kontext + Antwort; vollständiges Framework zusätzlich In-Domain-Daten/Annotationen. | Binäre Faithfulness; PPI betrifft Systemschätzungen | Query/Kontext/Antwort; volles Framework zusätzlich In-Domain-Annotationen | Zurückgestellt: Framework umfasst mehr als Claim–Source-Prüfung; eine reine Faithfulness-Komponente wäre separat zu isolieren. |
| [VERIFY (in FactBench)](https://aclanthology.org/2025.acl-long.1587/) – ACL 2025 | [ja](https://github.com/launchnlp/FactBench) (D); Gewichte offen / n.a. je Variante | Fakteneinheiten + iterative Suche + LLM | Langtext; ursprüngliche Referenz-/Suchpipeline | Unit-Labels und Halluzinationsscore | Originale FactBench-Pipeline verwendet Websuche | Zurückgestellt: anderer Evidenzzugriff; keine zusätzliche Websuche im festen VitaminC-Pilot. |
| [FActScore – Retrieve→LM](https://aclanthology.org/2023.emnlp-main.741/) – EMNLP 2023 | [ja](https://github.com/shmsw25/FActScore) (D); Gewichte offen / n.a. je Variante | Atomare Fakten + Retrieval + LM-Prüfung | Thema + ganze Antwort + registrierte Wissensquelle. | Anteil gestützter atomarer Fakten | Eigene Wissensquelle möglich; ursprüngliche LM-/API-Variante abhängig | Alternative mit Source-Adapter: konzeptionell relevant; RefChecker zunächst als konkrete offene Zerlegung eingerichtet. |
| [TrueTeacher – veröffentlichter Student](https://aclanthology.org/2023.emnlp-main.127/) – EMNLP 2023 | [ja](https://github.com/google-research/google-research) (D); Gewichte offen / n.a. je Variante | Distillierter T5-Konsistenzklassifikator | Quelldokument + Zusammenfassung/Claim im Modellprompt. | Konsistenzlabel bzw. Label-Token-Score | Öffentlicher 11B-Student; Teacher ist für dessen Inferenz nicht nötig | Zurückgestellt: passender Direktprüfer, aber großer zusätzlicher Klassifikator; kein gemessener Vorteil zu MiniCheck/AlignScore. |
| [RAGAs – Faithfulness](https://aclanthology.org/2024.eacl-demo.16/) – EACL Demo 2024 | [ja](https://github.com/vibrantlabsai/ragas) (D); Gewichte offen / n.a. je Variante | Framework; LLM-Statementprüfung | Frage + Antwort + bereitgestellter Kontext. | Faithfulness-Anteil gestützter Statements | Konkretes LLM-/Prompt-Backend erforderlich; Frameworkversion verändert sich | Zurückgestellt: austauschbares Backend statt eines einheitlichen Modellcheckpoints; Vergleich benötigt eigene vollständige Spezifikation. |
| [DAE / DAE-Weak](https://aclanthology.org/2021.naacl-main.114/) – NAACL 2021 | [ja](https://github.com/tagoyal/factuality-datasets) (D); Gewichte offen / n.a. je Variante | Dependency Arc Entailment | Quelldokument + Satz; Dependency-Parse des Satzes. | Lokale Entailment-/Fehlerscores | Parser und arcbezogenes Modell; Originalcode vorhanden | Zurückgestellt: Strukturdiagnose interessant; zusätzlicher Parser-/Legacy-Weg gegenüber aktuellem relationalem Pfad. |
| [Entity-level precision-source](https://aclanthology.org/2021.eacl-main.235/) – EACL 2021 | [ja](https://github.com/amazon-science/fact-check-summarization) (D); Gewichte eingerichtet (T) | NER + Entitätsabgleich; Hilfssignal | Source + Text; partieller Hinweis | Im Projekt Entity-Match-Anteil 0–1 | spaCy-Modell; genaue Stringgrenzen und fehlende Entitäten explizit behandelt | GEWÄHLT als Hilfssignal: prüft Entitätspräsenz, keine korrekten Relationen oder Jahreszahlen. Projektvariante, keine exakte Paper-Replikation. |
| [Sentence-BERT – Ähnlichkeit](https://aclanthology.org/D19-1410/) – EMNLP-IJCNLP 2019 | [ja](https://github.com/huggingface/sentence-transformers) (D); Gewichte eingerichtet (T) | Satzembeddings + Kosinus; Hilfssignal | Source + Text; partieller Hinweis | Im Projekt MiniLM-Cosinus −1 bis 1 | HF MiniLM; Fensterung und Mean-Pooling im Projekt | GEWÄHLT als Hilfssignal: thematisch/semantische Nähe. Hohe Ähnlichkeit belegt keinen Support und kann bei Widersprüchen auftreten. |
| [ConflictScore](https://aclanthology.org/2026.emnlp-main.2589/) – EMNLP 2026 | [ja](https://github.com/microsoft/ConflictScore) (D); Gewichte offen / n.a. je Variante | Claim × Grounding-Dokument; Quellenkonflikte | Source + Text; partieller Hinweis | CS-C und CS-R für widersprüchliche Evidenz | Mehrere Dokumente, Zerlegung und LLM-Labels; API-Pfad vorgesehen | Zurückgestellt: misst Konflikte zwischen Quellen, nicht automatisch Verifier-Uneinigkeit. Für spätere Mehrquellen-Robustheit interessant. |
| [SelfCheckGPT](https://aclanthology.org/2023.emnlp-main.557/) – EMNLP 2023 | [ja](https://github.com/potsawee/selfcheckgpt) (D); Gewichte offen / n.a. je Variante | Selbstkonsistenz über Antwort-Samples | Generator-Samples; kein Source-Supporturteil | Satzweise Halluzinations-/Konsistenzhinweise | Zusätzliche Generierungen desselben ursprünglichen Generators | Zurückgestellt: VitaminC stellt keine Generator-Samples bereit; kein Direkturteil gegen die feste Source. |
| [Semantic entropy](https://www.nature.com/articles/s41586-024-07421-0) – Nature 2024 | [ja](https://github.com/jlko/semantic_uncertainty) (D); Gewichte offen / n.a. je Variante | Semantische Cluster + Unsicherheit | Generator-Samples; kein Source-Supporturteil | Entropie, kein Unterstützungslabel | Mehrfachgenerierungen; Varianten ggf. mit Modellwahrscheinlichkeiten | Zurückgestellt: Generatorzugriff/Samples fehlen im aktuellen Datenformat; Unsicherheit ist kein Evidenznachweis. |
| [Citation faithfulness – Interventionstests](https://doi.org/10.1145/3731120.3744592) – ICTIR 2025; aktueller Verlagsabruf offen | [ja](https://github.com/jwallat/RAG-attributions) (D); Gewichte offen / n.a. je Variante | Interventionen im Generierungsprozess | RAG-System, Query, Quellen, Zitate; erneute Generierungen bei geänderten Kontexten. | Attributions-/Post-Rationalisierungsdiagnostik | Erneute Generierungen mit verändertem Kontext; Verlagsabruf offen | Kontextressource: nützlich für RQ4-Design; kein Drop-in-Signal für ein vorhandenes Claim–Source-Paar. |
| [eRAG](https://doi.org/10.1145/3626772.3657957) – SIGIR 2024; aktueller Verlagsabruf offen | [ja](https://github.com/alirezasalemi7/eRAG) (D); Gewichte offen / n.a. je Variante | Retrievalbewertung über Downstream-Nutzen | Query + einzelne Dokumente + Generator + Goldantwort / Downstream-Ziel. | Retrieval-/Antwortqualitätsmaße | Generator, mehrere Dokumente und Goldantworten; Verlagsabruf offen | Nicht im Pilot: untersucht Retrievalnutzen; die Source ist hier bereits vorgegeben. |
| [QuanTemp – Benchmark und Baselines](https://doi.org/10.1145/3626772.3657874) – SIGIR 2024; aktueller Verlagsabruf offen | [ja](https://github.com/factiverse/QuanTemp) (D); Gewichte offen / n.a. je Variante | Numerische/temporale Claims; Benchmark/Baselines | Einzelclaim + abgerufene oder Gold-Evidenz; kein fertiger langer Antwortverifier. | Veracity-Labels und quantitative Falltypen | Retrieval-/Klassifikationspipeline; Verlagsabruf offen | Kontext-/Datensatzressource: begründet Zahl-/Zeitdiagnostik, liefert noch keinen eingerichteten isolierten Datumschecker. |
| [SAFE](https://proceedings.neurips.cc/paper_files/paper/2024/hash/937ae0e83eb08d2cb8627fe1def8c751-Abstract-Conference.html) – NeurIPS 2024; zusätzliche Protokollquelle | [ja](https://github.com/google-deepmind/long-form-factuality) (D); API-/Suchbackend erforderlich | Atomare Fakten + LLM + Websuche | Langantwort gegen zusätzliche Webbelege | Faktenurteile und F1@K | Externe Suche und konkrete LLM-Version; nicht hier installiert | Zurückgestellt: anderer Evidenzbezug als der feste VitaminC-Source-Pilot. |

**Ergebnis der Auswahl:** MiniCheck und AlignScore bilden zwei direkte, unterschiedlich trainierte Unterstützungsschätzer. Lynx ergänzt einen separaten Faithfulness-Prüfer (PASS/FAIL). QAFactEval ergänzt den QA-Prüfweg, RefChecker eine explizite relationale Zerlegung. Entitätspräsenz und MiniLM-Cosinus sind günstige partielle Hinweise. Diese Kombination wurde technisch eingerichtet, weil sie unterschiedliche, dokumentierbare Ausgaben bei konstantem Source-Zugriff liefert. Ob das Panel gemeinsam besser ist oder einzelne Verifier zusätzlichen Nutzen liefern, muss die Auswertung/Ablation zeigen. Eine andere Familie allein ist kein Nachweis zusätzlicher Information.

**Konkrete Projektvarianten:** AlignScore nutzt den expliziten NLI-Kopf und unsere Fensteraggregation, nicht unverändert das originale `nli_sp`-Wrapperverfahren. RefChecker nutzt den originalen Mistral-Extractor, einen offenen NLI-Checker und eine dokumentierte Projektaggregation. Entity-Präsenz ist eine von der Literatur motivierte Projekt-Heuristik; MiniLM nutzt den gewählten HF-Checkpoint. Diese Anpassungen sind keine vollständigen Replikationen der jeweiligen Papers. MiniCheck verwendet nun Bespoke-MiniCheck-7B als spezialisierten generativen Prüfer mit festem Yes/No-Prüfauftrag. Historische Flan-T5-Ergebnisse behalten ihre ursprüngliche Modellidentität.

**Literaturbasis der Begründung:** TRUE (Honovich et al., NAACL 2022) und QAFactEval (Fabbri et al., NAACL 2022) motivieren die Untersuchung unterschiedlicher QA-/NLI-Prüfwege. SummaC (Laban et al., TACL 2022) begründet die Aufmerksamkeit für Granularität und Aggregation. Die Originalarbeiten zu MiniCheck, AlignScore und RefChecker begründen die jeweiligen Modellaufgaben. Nan et al. (EACL 2021) motivieren Entitätskonsistenz, Sentence-BERT (Reimers & Gurevych, EMNLP-IJCNLP 2019) die Embedding-Ähnlichkeit; die konkreten spaCy-/MiniLM-Checkpoints sind Implementierungsentscheidungen. Keine dieser Quellen beweist die Komplementarität unseres konkreten Ensembles auf VitaminC.

### Datensätze: Kriterien, Literatur und Ergebnis

Geprüft werden: (D1) vorhandenes Claim/Zieltext–Source-Paar, (D2) Übereinstimmung zwischen Labeldefinition und tatsächlich sichtbarer Evidenz, (D3) verfügbare Labels und Granularität, (D4) getrennte Trainings-/Entwicklungs-/Testdaten, (D5) Umfang und tatsächliche Zieltextlänge, (D6) Herkunft, Versionen und Überschneidungen sowie (D7) dokumentierte Nutzungsmöglichkeiten. Eine lange Source ist kein Nachweis einer langen Antwort. Referenzlabels eines Benchmarks werden nicht aus Verifier-Mehrheiten erzeugt.

Die Größen sind Literatur-/Autorenrelease-Angaben, keine neue Vollzählung sämtlicher Ressourcen. Datenfilter und Einheiten sind genannt. **VitaminC** ist der aktive In-domain-Datensatz (über `data.custom_jsonl` und den Split-Builder); weitere Benchmarks aus [planning/README.md](planning/README.md) sind noch ohne Adapter.

| Datensatz / Originalquelle | Labels / Einheit / Umfang | SFT und DPO | Ergebnis nach den Kriterien |
|---|---|---|---|
| [VitaminC, Schuster et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.52/) | Claim–Evidenz; SUPPORTS/REFUTES/NEI. Gesamt 370.653 Train / 63.054 Dev / 55.197 Test. Nur `real`: **248.953 / 42.290 / 34.481**. | Passender Dreiklassen-Trainingspool; DPO-Paare erst aus Judge-Antworten auf identische Trainingsprompts erzeugen. | **Aktiv gewählt:** direktes Paarformat, drei native Klassen, kontrastive Evidenz, offizielle Splits. `real` bezeichnet Revisionen; Claims sind konstruiert. |
| [FEVER, Thorne et al., NAACL 2018](https://aclanthology.org/N18-1074/) | 185.445 Claims; drei Klassen; Gold-Evidenz für SUPPORTS/REFUTES. | Nach dokumentierter Evidence-Aufbereitung möglich. | Zurückgestellt: kein vollständig unmittelbar gegebenes Paarformat für alle Klassen; NEI nicht über leere Quellen trivial erkennbar machen. Kein zusätzlicher Hauptdatensatz nötig. |
| [SciFact, Wadden et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.609/) / [Autoren-Paarfassung](https://huggingface.co/datasets/allenai/scifact_entailment) | Original 1.409 Claims; Pair-Release 919 Train / **340 Validation-Paare** mit Abstract und Verdict. | Technisch möglich, hier als spätere Transferprüfung zurückhalten. | Vorgemerkt: andere Domäne, drei Klassen. 340 Paare sind nicht 340 unabhängige Claims; Autoren-Validation als eigener externer Test nur ohne Tuning. |
| [TRUE, Honovich et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.287/) | Elf standardisierte Teilmengen; binär konsistent/inkonsistent. Rund 105.000 Zeilen als Summe der in Paper-Tabelle 2 genannten Auswertungspools, kein einheitlicher Train-Split. | Die für Evaluation reservierten Teilmengen nicht zum Fine-Tuning verwenden. | Gezielte spätere Teilmengen, kein pauschaler zusätzlicher unabhängiger Benchmark: TRUE-VitaminC stammt aus **VitaminC-Dev**. |
| [SummaC Benchmark, Laban et al., TACL 2022](https://aclanthology.org/2022.tacl-1.10/) | Sechs Dokument–Summary-Sammlungen, binär; Paper-Tabelle 1: **5.617 Val / 5.212 Test**. | Benchmark hat Val/Test; native separate Trainingsressourcen einzelner Komponenten gesondert betrachten. Keine fertigen Judge-DPO-Paare. | Vorgemerkt: vollständige mehrsätzige Texte. FRANK-Test 1.575 + SummEval-Test 850 nach Paperfassung als geplante spätere Auswahl. Aufbereitungs-/Labelversion pinnen. |
| [LLM-AggreFact / MiniCheck, Tang et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/) / [Autorenrelease](https://huggingface.co/datasets/lytang/LLM-AggreFact) | Binär supported/not supported; aktualisierte Elf-Quellen-Fassung 30.420 Dev / 29.320 Test. | Herausgeber untersagen Pretraining/Fine-Tuning dieser Benchmarkdaten, also auch DPO. | Optionale spätere Evaluation modellgenerierter Claims. Keine REFUTES/NEI-Trennung; Überschneidungen mit anderen Sammlungen prüfen. |
| [TrueTeacher, Gekhman et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.127/) / [Daten](https://huggingface.co/datasets/google/trueteacher) | Rund 1,4 Mio. modellgenerierte Zusammenfassungen, automatisch binär annotiert; Artikel über CNN/DM-ID ergänzen. | Für ein binäres Trainingsziel geeignet; negatives Label nicht beliebig REFUTES oder NEI zuordnen. Judge-DPO-Paare extra erzeugen. | Spätere Trainingsoption für eine erweiterte Textbewertung; aktuell nicht nötig und kein menschlich annotierter Ersatz für den Abschlusstest. |
| [RAGTruth, Niu et al., ACL 2024](https://aclanthology.org/2024.acl-long.585/) | RAG-Antworten mit Halluzinationsspans, native Aufgabe breiter als Einzelclaim-Verifikation. Historischer eigener Audit: 17.790 Rohantworten; Filterstand im Audit. | Nach gesonderter Konversion möglich; entspricht nicht unverändert unserem Dreiklassenziel. | Auf Nutzerentscheidung durch VitaminC ersetzt. Grund ist Aufgabenpassung, nicht behauptete generelle Ungeeignetheit oder schlechte Qualität. |
| [TofuEval, Tang et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.251/) | Dialogzusammenfassungen mit Satzannotation; historischer Audit rekonstruierte 1.776 gültige Antworten aus 100 Quellen, einschließlich Model-Extra. | Erst nach geprüfter Satz-/Antwortaggregation; keine fertigen DPO-Ziele. | Zurückgestellt: frühere Anforderung ≥8 Sätze und ≥200 Wörter ergab **0 Fälle**. Das ist keine Aussage gegen eine spätere Kurztext-/Claim-Verwendung. |
| [UniSumEval](https://aclanthology.org/2024.findings-emnlp.227/) und [DiverseSumm](https://aclanthology.org/2024.naacl-long.32/) | Historisch auf vollständige Antwortannotation und tatsächliche Antwortlänge geprüft; geprüfte DiverseSumm-Aufbereitung: [Wan et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.442/). | Keine aktuellen Trainingsdaten; projektspezifische Aufbereitung wäre erforderlich. | Kontextressourcen für das spätere Langtextziel; momentan kein weiterer Adapter. Das Wort `long` in Metadaten kann die Source bezeichnen. |

Der [historische Datenprüfbericht](docs/literature/data_pilot_audit_2026-11-29.txt) und seine [Längenstatistik](docs/literature/data_length_statistics_2026-11-29.json) dokumentieren die damaligen Filter, Zähleinheiten und Grenzen. Die damalige RAGTruth-Stichprobe wurde **nicht** zum aktuellen Datensatz erklärt. Weitere dort gesichtete Alternativen (LongEval, StorySumm, FaStFact, RAGChecker, FABLES) bleiben historische Kontextressourcen, keine aktiv eingesetzten Benchmarks.

**Überschneidungen:** TRUE und SummaC enthalten beide FRANK und SummEval; TRUE-MNBM und SummaC-XSumFaith verwenden dieselbe zugrunde liegende XSum-Annotationssammlung. Auch LLM-AggreFact übernimmt vorhandene Quellen. Gleiche Rohtexte mit anderer Binarisierung oder Filterung sind keine neuen unabhängigen Testfälle. Für eine Studie eine Fassung wählen, Quell-/Claim-IDs und Texte abgleichen und Teildatensätze getrennt berichten. Die SummaC-Zahlen oben gelten ausdrücklich für die Paperfassung; sie sind kein Versprechen identischer Zahlen in jeder späteren Konversion. Original-SummEval besitzt 1–5-Konsistenzbewertungen; die binären Benchmarks verlieren diese Abstufung ([SummEval-Paper](https://aclanthology.org/2021.tacl-1.24/)).

Auf VitaminC und SciFact bleiben die drei Klassen erhalten. Für binäre TRUE-/SummaC-Zusatztests wird nur zur Auswertung SUPPORTS gegen die beiden übrigen Klassen zusammengefasst; aus einem negativen binären Label wird kein REFUTES- oder NEI-Trainingsziel erfunden.

### Getroffene Festlegungen (VitaminC und Experiment)

| Status | Festlegung | Grund |
|---|---|---|
| Aktiv | VitaminC **`revision_type: real`**, offizielle HF-Splits nur **subsamplen** (nie mischen); ganze `case_id`-Gruppen | Kontrastive Evidenz intakt; gleiche Leakage-Disziplin wie Autoren-Split (pro Artikel). |
| Aktiv | Standard-Split **`thesis_default`** (~18k Zeilen): dev **2 000**, train **10 000**, validation **1 000**, test **5 000** | Verifier-Panel rechenbar; RQ-Budgets aus Planning; Profil `smoke` für Tests, optional voller real-Test später. |
| Aktiv | Judge **M0–M6**; Prompt-Leiter **M0 / M1 / M2**; drei Klassen wie `prompts/judge.schema.json` | RQ1–RQ3 in [planning/README.md](planning/README.md); M3/M4 Kontrolle mit/ohne Signale beim Training. |
| Aktiv | **Sieben** Verifier + Qwen3.5-4B; Originalcheckpoints, getrennte Umgebungen | Reproduzierbares Panel; kein behauptetes optimales Ensemble. |
| Aktiv | Gleiche Evidenz, gleicher Judge und Generierungsparameter; nur finale Scores + Skala im Prompt (M1/M2) | Signalzugabe als Variation; keine Goldlabels oder Verfahrenstexte in der Eingabe. |
| Aktiv | Rohwerte speichern; QAFactEval-Prompt **clip(raw/5,0,1)** mit festen Grenzen 0/5; missing = null | Keine aus Testdaten geschätzte Skalierung; echte 0 bleibt 0. |
| Aktiv | Konfliktanalyse auf gespeicherten rohen Support-Scores; primär MiniCheck/AlignScore | Diagnose natürlicher Verifier-Uneinigkeit, keine künstlichen Scoreänderungen. |
| Historisch | Früherer **1k-VitaminC-Pilot** (eigene CLI `pilot`, `configs/pilot.yaml`) | Entfernt; Zahlen nur noch in [data_pilot_audit](docs/literature/data_pilot_audit_2026-11-29.txt), nicht als aktueller Split. |
| Später | WiCE / RAGTruth / SciFact-Adapter; optional voller VitaminC-**test** real (~34,5k) mit `evaluation.phase: final` | OOD und Frozen-Bundle laut Planning; voller Test nur für Abschlussauswertung. |
| Später | DPO (RQ3): Präferenzpaare aus Train-Pool, gleicher Prompt, zwei Judge-Antworten | Keine Präferenzen aus Verifier-Mehrheiten erfinden. |

**VitaminC-Split erzeugen** (Pins in `data/*.lock.json`, Spezifikation in `data/vitaminc_split_spec.yaml`):

```bash
PYTHONPATH=src python scripts/build_vitaminc_split.py --profile thesis_default
# → data/vitaminc_thesis.jsonl, data/vitaminc_thesis.split_manifest.json
```

In `configs/base.yaml`: `data.custom_jsonl: data/vitaminc_thesis.jsonl`, dann `factcheck prepare`. Der eingefrorene **test**-Split bleibt bis zur finalen Auswertung von SFT/DPO unangetastet; **development** dient Prompt- und Verifier-Entwicklung.

### Konfliktanalyse (Diagnostik)

Der Ablauf bleibt M0 → sämtliche Verifier → M2. Nach dem vollständigen Signalpass entstehen erstmals die Konfliktdateien; nach M2 werden sie um gepaarte Judge-Ergebnisse ergänzt. Es werden **keine zusätzlichen Modellaufrufe** benötigt und keine Analysefelder dem Judge gezeigt.

| Festlegung | Bedeutung |
|---|---|
| Primärer Vergleich | MiniCheck und AlignScore: beide liefern im aktuellen Adapter einen rohen Supportscore 0–1. QAFactEval und RefChecker bleiben im Judge-Ensemble, erhalten hier zunächst keine ungeprüfte binäre Entscheidungsregel. |
| Referenzprojektion | Nur für diese Diagnose: SUPPORTS gegen {REFUTES, NOT ENOUGH INFO}. Die drei Originalreferenzen und alle Judge-Metriken bleiben erhalten. |
| Schwelle | Je Verifier 0,5, explizit **explorativ und nicht auf Thesis-Testdaten kalibriert**. Höher/gleich bedeutet supported; niedriger bedeutet not_supported, nicht zwingend contradicted. |
| Unsicherheitszone | Je Verifier zusätzlich das geschlossene Intervall 0,45–0,55. Schwellenentscheidungen bleiben gespeichert; die zweite Konfliktrate berücksichtigt nur Paare außerhalb beider Zonen. Diese ±0,05 sind eine fest deklarierte diagnostische Konvention, keine kalibrierte Konfidenz. |
| Unterschiedliche Nenner | Rate = gegensätzliche Entscheidungen / Paare mit zwei verfügbaren vergleichbaren Scores. Für die eindeutige Rate müssen zusätzlich beide außerhalb der Zonen liegen. Nenner 0 ergibt null, nicht 0 %. |
| Fehlende/fehlerhafte Werte | missing, error, fehlender Eintrag, ok-ohne-Score und rohe Supportwerte außerhalb 0–1 werden separat gezählt. Sie werden nicht als Gegenstimme oder 0 verwendet. |
| Hilfssignale | Entity-Match und Cosinus werden mit Status/Rohwert erfasst, aber nicht in Support-Abstimmungen einbezogen. Ihre Skalen messen andere Eigenschaften. |
| Gemeinsamer Fehler | Alle explizit verglichenen Verifier verfügbar und gegen die binäre Referenz falsch; getrennt von Uneinigkeit berichten. „Falsch“ bedeutet hier gegen das Datensatzlabel, nicht manuell bestätigte Wahrheit. |
| Judge-Vergleich | M0 falsch/ungültig → M2 richtig (improved); M0 richtig → M2 falsch/ungültig (harmed); beide richtig; beide falsch/ungültig. Netto-Accuracy-Gewinn = (improved − harmed) / N. Das beweist kein Vertrauen in einen bestimmten Verifier. |
| Unsicherheit der Auswertung | Explorativer Bootstrap über ganze Artikelgruppen mit konfigurierter Stichprobenzahl und Seed; vollständige Nenner und Klassen-/Datensatzaufschlüsselung. Keine Mehrfachvergleichskorrektur. |
| Manuelle Sichtung | Bis zu 50 reproduzierbar zufällige Fälle plus bis zu 50 weitere Konfliktfälle, ohne doppelte IDs. Tatsächliche Zahlen werden berichtet. Die angereicherte Sichtungsdatei dient keiner Prävalenzschätzung; Originalreferenzen werden nicht automatisch geändert. |

Konfiguration: `conflict_analysis` in `configs/base.yaml`. Regeln werden ausschließlich auf gespeicherte **rohe** Scores angewendet; die Promptnormalisierung beeinflusst die Konfliktanalyse nicht. Neue Verifier kommen nur mit ausdrücklich definierter Supportregel in den Vergleich. Die aktuelle Regel gilt für rohe 0–1-Supportscores; andere Skalen benötigen eine gesonderte Operationalisierung. Entity-/Ähnlichkeitsbackends werden als solche abgewiesen. Regeln, Seed, Quelldateiprüfsummen und Analysecode werden protokolliert.

Konfliktanalyse-Ausgabe (z. B. aus Readiness oder später aus Eval-Läufen):

```text
conflict_analysis/summary.json        Raten, Nenner, Artikel-Bootstrap, Muster, Klassen, Judge-Übergänge
conflict_analysis/examples.jsonl      Alle Fälle mit Originalreferenz, Scores und Diagnoseentscheidungen
conflict_analysis/review_sample.jsonl Reproduzierbare zufällige und konfliktangereicherte Sichtung
```

Die **zehn VitaminC-Dev-Readiness-Fälle** lassen sich ohne neue Modellaufrufe nachauswerten:

```bash
python scripts/check_readiness.py --config configs/base.yaml --conflicts \
  --readiness-dir artifacts/readiness_cluster
```

Auf dem Cluster: `configs/cluster.yaml`. Gespeicherte Signale und Judge-Prompts werden vor der Nachauswertung abgeglichen.

### Literaturregister der Kandidatenprüfung

Die Kennungen entsprechen der historischen Belegdatei. Die Quellen dienten der Aufgaben-/Methoden- und Integrationsprüfung, nicht einer gemeinsam reproduzierten Qualitätsrangliste. Methodische Fundstellen und offene Prüfungen sind im JSON-Register enthalten. Das Quellenprüfungsprotokoll vom 29.11.2026 aktualisiert Erreichbarkeit/Metadaten, nicht den behaupteten Leseumfang.

- **FactCC**: [Evaluating the Factual Consistency of Abstractive Text Summarization](https://aclanthology.org/2020.emnlp-main.750/) (EMNLP 2020); [Autoren-Code](https://github.com/salesforce/factCC).
- **SummaC**: [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://aclanthology.org/2022.tacl-1.10/) (TACL 2022); [Autoren-Code](https://github.com/tingofurro/summac).
- **AlignScore**: [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function](https://aclanthology.org/2023.acl-long.634/) (ACL 2023); [Autoren-Code](https://github.com/yuh-zha/AlignScore).
- **FENICE**: [FENICE: Factuality Evaluation of summarization based on Natural language Inference and Claim Extraction](https://aclanthology.org/2024.findings-acl.841/) (Findings ACL 2024); [Autoren-Code](https://github.com/Babelscape/FENICE).
- **QAGS**: [Asking and Answering Questions to Evaluate the Factual Consistency of Summaries](https://aclanthology.org/2020.acl-main.450/) (ACL 2020); [Autoren-Code](https://github.com/W4ngatang/qags).
- **FEQA**: [FEQA: A Question Answering Evaluation Framework for Faithfulness Assessment in Abstractive Summarization](https://aclanthology.org/2020.acl-main.454/) (ACL 2020); [Autoren-Code](https://github.com/esdurmus/feqa).
- **QAFactEval**: [QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization](https://aclanthology.org/2022.naacl-main.187/) (NAACL 2022); [Autoren-Code](https://github.com/salesforce/QAFactEval).
- **Q2**: [Q2: Evaluating Factual Consistency in Knowledge-Grounded Dialogues via Question Generation and Question Answering](https://aclanthology.org/2021.emnlp-main.619/) (EMNLP 2021); [Autoren-Code](https://github.com/orhonovich/q-squared).
- **MQAG**: [MQAG: Multiple-choice Question Answering and Generation for Assessing Information Consistency in Summarization](https://aclanthology.org/2023.ijcnlp-main.4/) (IJCNLP-AACL 2023); [Autoren-Code](https://github.com/potsawee/mqag0).
- **FactGraph**: [FactGraph: Evaluating Factuality in Summarization with Semantic Graph Representations](https://aclanthology.org/2022.naacl-main.236/) (NAACL 2022); [Autoren-Code](https://github.com/amazon-science/fact-graph).
- **SRLScore**: [Evaluating Factual Consistency of Texts with Semantic Role Labeling](https://aclanthology.org/2023.starsem-1.9/) (*SEM 2023); [Autoren-Code](https://github.com/heyjing/SRLScore).
- **FineGrainFact**: [Interpretable Automatic Fine-grained Inconsistency Detection in Text Summarization](https://aclanthology.org/2023.findings-acl.402/) (Findings ACL 2023); [Autoren-Code](https://github.com/kenchan0226/FineGrainedFact).
- **FIZZ**: [FIZZ: Factual Inconsistency Detection by Zoom-in Summary and Zoom-out Document](https://aclanthology.org/2024.emnlp-main.3/) (EMNLP 2024); [Autoren-Code](https://github.com/plm3332/FIZZ).
- **MiniCheck**: [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents](https://aclanthology.org/2024.emnlp-main.499/) (EMNLP 2024); [Autoren-Code](https://github.com/Liyan06/MiniCheck).
- **VeriScore**: [VeriScore: Evaluating the factuality of verifiable claims in long-form text generation](https://aclanthology.org/2024.findings-emnlp.552/) (Findings EMNLP 2024); [Autoren-Code](https://github.com/Yixiao-Song/VeriScore).
- **VeriFastScore**: [VeriFastScore: Speeding up long-form factuality evaluation](https://aclanthology.org/2025.findings-emnlp.491/) (Findings EMNLP 2025); [Autoren-Code](https://github.com/RishanthRajendhran/VeriFastScore).
- **VeriFact**: [VeriFact: Enhancing Long-Form Factuality Evaluation with Refined Fact Extraction and Reference Facts](https://aclanthology.org/2025.emnlp-main.905/) (EMNLP 2025); [Autoren-Code](https://github.com/launchnlp/VeriFact).
- **ACUEval**: [ACUEval: Fine-grained Hallucination Evaluation and Correction for Abstractive Summarization](https://aclanthology.org/2024.findings-acl.597/) (Findings ACL 2024); [Autoren-Code](https://github.com/meetdavidwan/acueval).
- **RefChecker**: [Knowledge-Centric Hallucination Detection](https://aclanthology.org/2024.emnlp-main.395/) (EMNLP 2024); [Autoren-Code](https://github.com/amazon-science/RefChecker).
- **AttrScore**: [Automatic Evaluation of Attribution by Large Language Models](https://aclanthology.org/2023.findings-emnlp.307/) (Findings EMNLP 2023); [Autoren-Code](https://github.com/OSU-NLP-Group/AttrScore).
- **ARES**: [ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems](https://aclanthology.org/2024.naacl-long.20/) (NAACL 2024); [Autoren-Code](https://github.com/stanford-futuredata/ARES).
- **VERIFY**: [FactBench: A Dynamic Benchmark for In-the-Wild Language Model Factuality Evaluation](https://aclanthology.org/2025.acl-long.1587/) (ACL 2025); [Autoren-Code](https://github.com/launchnlp/FactBench).
- **FActScore**: [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://aclanthology.org/2023.emnlp-main.741/) (EMNLP 2023); [Autoren-Code](https://github.com/shmsw25/FActScore).
- **TrueTeacher**: [TrueTeacher: Learning Factual Consistency Evaluation with Large Language Models](https://aclanthology.org/2023.emnlp-main.127/) (EMNLP 2023); [Autoren-Code](https://github.com/google-research/google-research).
- **RAGAS**: [RAGAs: Automated Evaluation of Retrieval Augmented Generation](https://aclanthology.org/2024.eacl-demo.16/) (EACL Demo 2024); [Autoren-Code](https://github.com/vibrantlabsai/ragas).
- **Goyal2021**: [Annotating and Modeling Fine-grained Factuality in Summarization](https://aclanthology.org/2021.naacl-main.114/) (NAACL 2021); [Autoren-Code](https://github.com/tagoyal/factuality-datasets).
- **EntityLevel**: [Entity-level Factual Consistency of Abstractive Text Summarization](https://aclanthology.org/2021.eacl-main.235/) (EACL 2021); [Autoren-Code](https://github.com/amazon-science/fact-check-summarization).
- **SentenceBERT**: [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/) (EMNLP-IJCNLP 2019); [Autoren-Code](https://github.com/huggingface/sentence-transformers).
- **ConflictScore**: [ConflictScore: Identifying and Measuring How Language Models Handle Conflicting Evidence](https://aclanthology.org/2026.emnlp-main.2589/) (EMNLP 2026); [Autoren-Code](https://github.com/microsoft/ConflictScore).
- **SelfCheckGPT**: [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models](https://aclanthology.org/2023.emnlp-main.557/) (EMNLP 2023); [Autoren-Code](https://github.com/potsawee/selfcheckgpt).
- **SemanticEntropy**: [Detecting hallucinations in large language models using semantic entropy](https://www.nature.com/articles/s41586-024-07421-0) (Nature 2024); [Autoren-Code](https://github.com/jlko/semantic_uncertainty).
- **CitationFaithfulness**: [Correctness is not Faithfulness in RAG Attributions](https://doi.org/10.1145/3731120.3744592) (ICTIR 2025); [Autoren-Code](https://github.com/jwallat/RAG-attributions).
- **eRAG**: [Evaluating Retrieval Quality in Retrieval-Augmented Generation](https://doi.org/10.1145/3626772.3657957) (SIGIR 2024); [Autoren-Code](https://github.com/alirezasalemi7/eRAG).
- **QuanTemp**: [QuanTemp: A real-world open-domain benchmark for fact-checking numerical claims](https://doi.org/10.1145/3626772.3657874) (SIGIR 2024); [Autoren-Code](https://github.com/factiverse/QuanTemp).

Weitere in der Aufgaben-/Auswahlbegründung genutzte Grundlagen: [AIS – Attributable to Identified Sources](https://aclanthology.org/2023.cl-4.2/) für Evidenzbezug; [Guo et al., ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) für die Trennung von Scores und kalibrierten Wahrscheinlichkeiten; [DPO, Rafailov et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) für das Präferenzformat; [Dror et al., ACL 2018](https://aclanthology.org/P18-1128/) als Hintergrund gepaarter Vergleiche. Die Resampling-Einheit Artikel ist eine Projektanpassung an die abhängigen Kontrastfälle. Wohlin (EASE 2014, [DOI](https://doi.org/10.1145/2601248.2601268)) und Kitchenham/Charters (EBSE-2007-01, technischer Bericht) sind im historischen Protokoll methodische Orientierung, kein Nachweis tatsächlich vollständig durchgeführten Snowballings oder eines begutachteten Kitchenham-Berichts.

## Daten und CLI

Benchmark-Adapter (WiCE, RAGTruth, SciFact, …) sind in Arbeit. Für VitaminC: Split bauen (siehe oben) oder eigene kanonische `Example`-JSONL unter `data.custom_jsonl` referenzieren.

```bash
factcheck --config configs/base.yaml prepare
factcheck --config configs/base.yaml score --split development --conditions M1   # zuerst Dev
factcheck --config configs/base.yaml evaluate --split development --conditions M0 M1 M2
```

`prepare` schreibt Partitionen unter `artifacts/data/*.jsonl` und `dataset_manifest.json`. **Einmal** `score` pro Split materialisiert Verifier-Features (SQLite-Cache unter `.cache/signals.sqlite`); mehrere `evaluate`-Bedingungen nutzen dieselben Features.

Weitere Befehle:

```bash
factcheck --config configs/base.yaml doctor
factcheck compare --left …/predictions.jsonl --right …/predictions.jsonl \
  --left-condition M0 --right-condition M2 --dataset … --output comparison.json
```

Offizieller **`test`**-Split: erst mit `evaluation.phase: final` in der Config und nach Abschluss von Prompt-/Trainingsentscheidungen. Während der Entwicklung **test** nicht für Tuning oder Schwellenwahl verwenden.

## Cluster und Readiness

Auf dem LMU-Cluster liegt der Git-Checkout unter `/nfs/data8/fuchs/FactCheck`. Dort ist `configs/cluster.yaml` mit getrennten Umgebungen für moderne Modelle und Legacy-Worker vorgesehen. Rechenarbeit erfolgt ausschließlich über Slurm. Einrichtung und Readiness (zehn VitaminC-Dev-Fälle) sind in [docs/cluster.md](docs/cluster.md) beschrieben; aktuelle Prüfergebnisse stehen in [docs/validation.md](docs/validation.md).

Im Projekt ist eine Python-3.12-Umgebung unter `.venv` eingerichtet. Für eine Neuinstallation:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt -e '.[models,train,test]'
```

Zehn reale VitaminC-Dev-Fälle für Integrationstests (kein Benchmark):

```bash
python scripts/check_readiness.py --config configs/base.yaml --prepare
```

Details: [docs/cluster.md](docs/cluster.md).

## Verifier und Signale

| Komponente | Modell / Quelle |
|---|---|
| MiniCheck | `bespokelabs/Bespoke-MiniCheck-7B`, isolierter InternLM2-Worker |
| Lynx | `PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct`, nativer Llama-3-Prüfer |
| AlignScore | `yzha/AlignScore`, `AlignScore-large.ckpt`, ursprüngliche Modellklasse und expliziter NLI-Kopf |
| QAFactEval | ursprüngliches Salesforce-Repository und originale QA-/LERC-QUIP-Artefakte |
| RefChecker | `dongyru/Mistral-7B-Claim-Extractor` + `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` |
| Entity-Präsenz | `spacy/en_core_web_lg` |
| Semantische Ähnlichkeit | `sentence-transformers/all-MiniLM-L6-v2` |

Lynx ist als siebter Verifier in den Bedingungen mit Verifier-Panel (M1–M6) aufgenommen und läuft nativ in der bestehenden
Transformers-5-Umgebung. Modellrevision und Download-Schlüssel `lynx.model` sind festgehalten.
Der [Autorenprompt](https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct) wird als
Benutzernachricht mit QUESTION, DOCUMENT und ANSWER verwendet. Alle bereitgestellten Evidenztexte
werden zusammengeführt; der vollständige Claim ist die ANSWER. Als QUESTION wird für alle
Beispiele dieselbe feste Prüffrage aus `fixed_question` verwendet:
`Is the answer faithful to the document?` Ursprüngliche Datensatzfragen werden nicht verwendet.
Dies ist eine dokumentierte Anpassung der Eingaben an Dokument–Claim-Paare bei unverändertem
Autorenprompt. Goldlabels und sonstige Metadaten werden nicht übergeben. Die feste Prüffrage ist
über die Verifier-Konfiguration Bestandteil der Cache- und Feature-Identität.

Die Ausgabe muss strikt ein JSON-Objekt mit `REASONING` (Text oder Liste von Texten) und
`SCORE` (`PASS` oder `FAIL`) sein. `Signal.label` bewahrt dieses Urteil. Der numerische Wert
1 bzw. 0 ist ausschließlich seine Kodierung, keine Konfidenz oder kalibrierte Wahrscheinlichkeit.
Ungültige oder abgeschnittene Antworten sind technische Fehler mit leerem Score, kein `FAIL`.
Rohantwort und Begründung werden im Signalprotokoll gespeichert; der Judge erhält weiterhin nur
Score und Skalenbeschreibung. Ein `FAIL` unterscheidet Widerspruch und fehlenden Beleg nicht.

Das dokumentierte Kontextbudget von 8.000 Tokens umfasst Eingabe und Ausgabe: standardmäßig
7.400 Eingabetokens und höchstens 600 Ausgabetokens. Zu lange Eingaben werden sichtbar abgewiesen,
nicht abgeschnitten oder automatisch in unabhängig beurteilte Ausschnitte zerlegt.
Auch für ClaimVerify/MeetingBank gilt die dokumentierte feste Prüffrage. Die Modellkarte nennt
unter anderem RAGTruth als Trainingsquelle; Benchmarkergebnisse sind entsprechend einzuordnen.
Die Gewichte stehen unter CC BY-NC 4.0. Der Einbindungstest ersetzt keinen Prüflauf mit den 8B-Gewichten.

Einrichtung auf dem Cluster:

```bash
sbatch scripts/cluster_setup.sh models --keys lynx.model
sbatch scripts/cluster_readiness.sh lynx
```

Für einen neuen vollständigen M2-Lauf (bzw. jede Bedingung mit Panel) sind auch die Lynx-Signale neu zu berechnen. Bestehende
Ergebnisdateien und historische Panelkonfigurationen bleiben Dokumentation ihres ursprünglichen Laufs.

Für neue Berechnungen verwenden AlignScore und MiniCheck standardmäßig `scoring: paper`.
[AlignScore, §3.5](https://aclanthology.org/2023.acl-long.634/) gruppiert vollständige Quellsätze nach der
350-Wort-Heuristik des Originalcodes. Der höchste NLI-Score pro Claimsatz geht in den Mittelwert ein.
[Bespoke-MiniCheck-7B](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B) nutzt den
Autoren-Chatprompt und die Wahrscheinlichkeit für ein als `Yes` dekodiertes erstes Ausgabetoken
innerhalb der fünf wahrscheinlichsten Tokens. Der Nenner umfasst das vollständige Vokabular;
es wird kein Yes/No-Softmax berechnet. Der Claim wird in Sätze zerlegt. Pro Satz zählt der höchste
Score über die Quellblöcke; der finale Score ist das Minimum dieser Satzscores. Diese Aggregation
entspricht dem Bespoke-Pfad des eingesehenen Autoren-Codes. Der Projektadapter passt vollständige
Quellsätze an das tatsächliche Tokenbudget des Chatprompts an (standardmäßig 32.768 inklusive
Prompt und Claim). Zu lange Claims oder einzelne Quellsätze führen zu einem sichtbaren Fehler;
es wird nichts still abgeschnitten. Mehrere Evidenztexte werden einzeln segmentiert, damit ihre
Quellenzuordnung erhalten bleibt. Dies ist eine dokumentierte Projektanpassung der Chunkbildung.

Die historische Flan-T5-Variante bleibt für explizite alte Konfigurationen verfügbar: 500-Wort-Blöcke,
vollständiger Claim, maximaler Supportscore, ursprüngliche Trunkierung. Die neue Modellrevision,
Worker-Dateien und Paketversionen gehen in die Signalidentität ein; alte Features werden nicht als
Bespoke-Ergebnisse wiederverwendet.

Lokal wird nach der Paketinstallation das englische Satzmodell mit
`python -m nltk.downloader punkt_tab` eingerichtet. Auf dem Cluster übernimmt das
`scripts/cluster_setup.sh main`. Die Prüfsummen der Wortsegmentierungsdaten werden mit den
Scores gespeichert. Historische Läufe verwendeten überlappende 120/30-Wortfenster. Diese Variante
lässt sich pro Verifier mit `scoring: shared_windows` auswählen. Bestehende Ergebnisdateien dokumentieren
den jeweiligen historischen Lauf. Für einen Vergleich mit der Paper-Variante werden die neuen
Scores separat berechnet.

Bespoke benötigt wegen seines InternLM2-Modellcodes eine eigene Umgebung; die Qwen-Umgebung
mit Transformers 5 bleibt bestehen. Auf dem Cluster wird sie mit
`sbatch scripts/cluster_setup.sh minicheck` eingerichtet. Anschließend lädt
`sbatch scripts/cluster_setup.sh models --keys minicheck.model` den fest versionierten Checkpoint
inklusive Modellcode und prüft die Vollständigkeit aller vier Gewichtsshards. Vor einem vollständigen Panel-`score` folgt `sbatch scripts/cluster_readiness.sh minicheck`.
Bestehende Flan-T5-Läufe dürfen nicht mit geänderter Konfiguration fortgesetzt werden.

Für einen lokalen Lauf kann die Umgebung mit `python3.12 -m venv .venvs/minicheck` und
`.venvs/minicheck/bin/python -m pip install -r workers/minicheck-requirements.txt` eingerichtet werden.
Der Worker wählt das verfügbare Gerät; die Clusterkonfiguration setzt CUDA. Für Bespoke ist ein
vollständiger GPU-Prüflauf mit den 7B-Gewichten noch erforderlich. Die Gewichte stehen unter
CC BY-NC 4.0, siehe [Modelllizenz](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B/blob/main/License.md).

Hugging-Face-Revisionen sind in `configs/models.lock.json` festgehalten. Verifier laufen nacheinander und werden vor dem Judge freigegeben. Fehlende Scores erscheinen im Prompt als `null`, niemals künstlich als 0. Technische Signalfehler brechen die Standardkonfiguration sichtbar ab. Status, Gründe, Teilprüfungen und weitere Rohdetails bleiben in den gespeicherten Signalergebnissen erhalten.

Der Judge-Prompt enthält ausschließlich Aufgabenstellung, Claim, Source und je Verifier den finalen `score` sowie eine kurze `scale`-Angabe. Stärken-/Schwächenbeschreibungen, Verfahrensbeschreibungen, lokale Labels, Triplets, QA-Anzahlen und andere Zwischenstatistiken werden nicht übergeben. Die Skalen stehen separat unter `prompt_signal_scales` in `configs/base.yaml`; sie verändern weder Rohscores noch deren Cache. MiniCheck und AlignScore werden mit `0=not supported, 1=supported` beschriftet, Entity-Präsenz mit Match-Anteil und Cosinusähnlichkeit mit `-1 to 1`. QAFactEval wird für den Prompt mit `clip(score / 5, 0, 1)` auf 0–1 skaliert. Grundlage ist die 1–5-Skala des LERC-Modells mit der zusätzlichen QAFactEval-Nullwertung für unbeantwortbare Fragen. Die festen Eingangsgrenzen 0 und 5 stehen unter `prompt_score_normalization`; sie werden nicht aus Thesis-Testdaten geschätzt. Der Originalscore bleibt in Cache, Features und Ergebnisdateien erhalten. Metadaten speichern den normierten Promptwert und ein Clipping-Flag; die Metriken berichten Ausreißerzahl/-anteil und Rohwertminimum/-maximum. Fehlende Werte bleiben null. Der normierte Wert ist keine kalibrierte Wahrscheinlichkeit.

MiniCheck und AlignScore liefern hier Unterstützungsscores; ein niedriger Wert entscheidet nicht allein zwischen `REFUTES` und `NOT ENOUGH INFO`. Diese Unterscheidung muss der Judge anhand der Quelle und aller verfügbaren Hinweise treffen.

### Promptvarianten (Bedingungen M0–M6)

| Bedingung | Vorlage | Eingabe und zusätzliche Hinweise |
|---|---|---|
| M0, M3 | `prompts/m0.txt` | Claim und Source; ohne Verifier-Signale (M3 = SFT-Kontrolle mit gleichem Prompt) |
| M1 | `prompts/m1.txt` | Claim, Source und finale Verifier-`score`-/`scale`-Einträge (`verifier_signals`) |
| M2, M4–M6 | `prompts/m2.txt` | wie M1 plus Skalenbedeutungen je Verifier im Prompt |
| (Ablationsvariante) | `prompts/m2_error.txt` | wie M2 plus veröffentlichte Fehlerprofile; optional, nicht standardmäßig in `configs/base.yaml` |

Alle Vorlagen fordern dasselbe **drei-Klassen-JSON** wie `prompts/judge.schema.json`: `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`. Die Zuordnung liegt in `condition_prompts` in `configs/base.yaml`.

| Fehlermuster im Prompt | Wissenschaftliche Grundlage |
|---|---|
| MiniCheck · Wortüberlappung und Paraphrasen | [Godbole & Jia (2025), §4.1](https://aclanthology.org/2025.findings-acl.1175/) |
| AlignScore · Änderungen an Namen und Zahlenformaten | [Wang et al. (2024), Tabelle 1](https://aclanthology.org/2024.naacl-industry.27/) |
| QAFactEval · Abdeckung und falsche Annahmen in generierten Fragen | [Kamoi et al. (2023), §5](https://aclanthology.org/2023.eacl-main.11/) |
| RefChecker · fehlende Zeit- und Kontextangaben in Tripeln | [Hu et al. (2024), Limitations](https://aclanthology.org/2024.emnlp-main.395/) |
| Entity-Check · Grenzen und Typen erkannter Erwähnungen, allgemeine NER-Evidenz | [Kim et al. (2024), Fehleranalyse](https://aclanthology.org/2024.acl-long.134/) |
| Similarity · hohe Ähnlichkeit trotz Negation | [Chiang et al. (2023), Abbildung 1](https://aclanthology.org/2023.repl4nlp-1.24/) |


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

Auf Apple Silicon wird dieser alte Linux/amd64-Container emuliert. Worker-Umgebungen vor großen `score`/`evaluate`-Läufen installieren und versionieren. Der Stand der Prüfungen mit Originalgewichten steht in [docs/validation.md](docs/validation.md).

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
- `accuracy`, `macro_f1`, `balanced_accuracy`, Kennzahlen je Klasse und Konfusionsmatrix über alle ausgewerteten Beispiele, einschließlich Fehlern ungültiger Ausgaben.
- `accuracy_on_valid_outputs`: zusätzliche Diagnose nur für erfolgreich ausgewertete Ausgaben; ersetzt nicht die primäre Accuracy.
- `false_accept_rate`: Anteil der REFUTES-/NEI-Referenzen, die fälschlich als SUPPORTS akzeptiert werden. Ausgabeabdeckung immer mitbetrachten.
- Gepaarte Differenzen M0 → M2 (bzw. konfigurierte Judge-Paare) mit Bootstrap-Konfidenzintervallen über Wikipedia-Artikelgruppen.

## Ergebnisse und Nachvollziehbarkeit

Pro `evaluate`-Lauf unter `runs/<id>/`:

```text
predictions.jsonl          Judge-Ausgaben inkl. Rohantwort, Gold, Signale, Formatflags
metrics.json               Format- und Klassifikationsmetriken je Bedingung
manifest.json              Config, Code-Snapshot, Daten-/Modell-Pins, Umgebung
source_snapshot/           Kopie der zum Laufzeitpunkt relevanten Repo-Dateien
```

SQLite puffert Zwischenergebnisse; Wiederaufnahme mit `evaluate --resume-run`. SFT/DPO: `factcheck train` (benötigt vorbereitete `train`/`validation`-Partitionen).

Weitere methodische Festlegungen: [docs/methodology.md](docs/methodology.md). Technischer Prüfstand: [docs/validation.md](docs/validation.md).
