# Auswahlprotokoll für Verifier und ergänzende Prüfsignale

**Masterarbeit:** Learning Evidence-Conditioned Trust over Verifier Signals  
**Version:** 1.0 – Arbeitsprotokoll  
**Stand:** 28. November 2026

Dieses Protokoll legt die Regeln für die anschließende Kandidatensuche fest. Es trifft keine endgültige Ensemble-Auswahl. Änderungen werden versioniert und auf bereits geprüfte Kandidaten nachvollziehbar angewendet.

**Nutzung des Dokuments:** Abschnitte 5–7 bilden das eigentliche Auswahlprotokoll. Abschnitt 8 hält offene Entscheidungen fest; Abschnitt 9 enthält den Suchplan. Abschnitte 2–4 sind übernommenes, noch gezielt zu prüfendes Begleitmaterial.

**Herkunft:** Überarbeitete Fassung des vom Nutzer bereitgestellten KI-Rechercheberichts. Die Ursprungsdatei bleibt unverändert. Bei dieser Überarbeitung wurden keine neue Kandidatensuche und keine vollständige unabhängige Prüfung der übernommenen Literaturangaben durchgeführt. Suchhandlungen eines fremden KI-Systems werden nicht als eigene Recherchehandlungen ausgewiesen.

## 1. Methodisches Vorgehen und Kennzeichnung

Empfohlen wird eine **protokollgestützte, strukturierte Literaturrecherche mit dokumentierter Suche und Zitationsverfolgung**. Ausgehend von offenen Aufgabenbegriffen werden Kandidaten gesucht, nach festgelegten Pflichtkriterien geprüft und anhand beschreibender Vergleichskriterien erfasst. Methodenfamilien entstehen aus der Literatur; sie werden nicht vorab vorgeschrieben.

Für dieses Projekt wird zunächst eine von einer Person durchgeführte Sichtung vorgesehen. Ein vollständiges systematisches, Scoping- oder Rapid-Review wird nicht beansprucht. Ob zusätzliche Anforderungen gelten, richtet sich nach den Vorgaben der Masterarbeit. Eine zweite Sichtung oder ein Flussdiagramm kann ergänzend vereinbart werden, ist in diesem Arbeitsprotokoll aber keine Pflicht.

Festgehalten werden Suchdatum, tatsächlich abgefragte Plattform, genaue Anfrage, Filter, betrachteter Suchumfang, gefundene Kandidaten und Auswahlentscheidungen. Verweise auf Datenbanken hinter einer Suchmaschine werden nicht als eigenständige Datenbanksuchen gezählt. Die Zitationsverfolgung wird als Rückwärts- bzw. Vorwärtssuche dokumentiert.

Als methodische Orientierung dienen die Protokoll- und Auswahlprinzipien von Kitchenham/Charters sowie Wohlins Snowballing-Leitlinien. PRISMA ist eine mögliche Orientierung für die Darstellung des Suchwegs; eine vollständige Umsetzung oder Konformität wird nicht behauptet. Die zugehörigen methodischen Quellen sind im Quellenverzeichnis aufgeführt und vor einer Verwendung im Methodenkapitel selbst zu prüfen.

Kennzeichnung des Begleitmaterials:
- **[L]**: einer Quelle zugeschriebener Literaturbefund; die Kennzeichnung bedeutet nicht, dass der Autor dieser Masterarbeit die Quelle bereits selbst geprüft hat.
- **[M]**: methodische Empfehlung, die auf dieses Projekt übertragen wird.
- **[P]**: projektspezifische Entscheidung oder begründete Annahme.

Die fünf Pflichtkriterien sind bewusste Auswahlentscheidungen dieses Projekts. Die Vergleichskriterien erzeugen keine gewichtete Rangliste. Erwarteter Zusatznutzen und Komplementarität bleiben zunächst Hypothesen und werden später auf Entwicklungsdaten untersucht.

---

## 2. Herkunft und Prüfstatus der orientierenden Recherche

Der KI-Ausgangsbericht nennt den 28. November 2026 als Suchdatum und behauptet 18 ausgeführte Websuchanfragen sowie ergänzende Prüfungen durch einen Hilfsagenten. Er listet dafür Suchstrings und mehrere aufgerufene Plattformen auf.

Diese Angaben wurden bei der vorliegenden Überarbeitung **nicht anhand der ursprünglichen Werkzeugprotokolle unabhängig bestätigt**. Sie sind Angaben des KI-Ausgangsberichts, kein Nachweis einer vom Verfasser der Masterarbeit selbst durchgeführten Datenbankrecherche. Die Suchstrings und ursprünglichen Aussagen bleiben in der unveränderten Ausgangsdatei dokumentiert.

Der Ausgangsbericht erklärt selbst, dass kein systematisches Snowballing durchgeführt wurde. Eine vollständige Literaturabdeckung wird nicht angenommen. Auch die dort behauptete vollständige Peer-Review-Prüfung aller inhaltlich verwendeten Arbeiten wird hier nicht als bestätigt übernommen.

**Verwendung:** Die Literaturhinweise in Abschnitt 3 dienen der Orientierung und als Ausgangspunkte für die eigene Prüfung. Bevor Aussagen in die Masterarbeit eingehen, werden Originalquelle, Fundstelle, Publikationsstatus und gegebenenfalls die konkrete Implementierung geprüft. Die eigene Kandidatensuche wird ab Beginn separat nach Abschnitt 9 protokolliert.

Für die Quellenprüfung werden mindestens Titel bzw. DOI, verwendete Fassung, Fundstelle, Prüfdatum und Status festgehalten. Eine KI-Zusammenfassung oder ein aggregierter Suchtreffer ersetzt diese Prüfung nicht.

---

## 3. Übernommene Literaturhinweise und ihre mögliche Bedeutung

**Prüfstatus:** Dieser Abschnitt übernimmt Literaturhinweise aus der Ausgangsfassung. Er ist Begleitmaterial und keine vollständig verifizierte Literatursynthese. Insbesondere Leistungszahlen, Implementierungsabhängigkeiten und Aussagen über den aktuellen Betrieb von Diensten müssen vor der wissenschaftlichen Verwendung an den Originalquellen geprüft werden.

### 3.1 Begriff und Formulierung der Aufgabe

- [L] **AIS – Attributable to Identified Sources** (Rashkin et al., Computational Linguistics 49(4):777–840, 2023): Ein Rahmen, nach dem eine NLG-Ausgabe, die etwas über die Welt aussagt, gegen eine *unabhängige, bereitgestellte* Quelle geprüft wird.\[14\] Die Annotation verläuft zweistufig: zuerst Interpretierbarkeit, dann Attribution.\[15\] Bewertet wurde satzweise im Kontext der gesamten Ausgabe.\[16\]
- [L] **TRUE** (Honovich et al., NAACL 2022): Führt 11 Datensätze in ein einheitliches binäres Schema der „factual consistency“ zusammen und vergleicht 12 Metriken. Die Arbeit kritisiert, dass frühere Meta-Evaluationen nur Korrelationen auf Systemebene berichteten und dadurch die Genauigkeit auf Beispielebene unklar blieb. Ergebnis über die 11 Datensätze: Großskalige NLI- und QG-QA-Ansätze erzielen laut Abstract „strong and complementary results“ und sind laut Fazit „highly complementary“.
- [L] **LLM-AggreFact / MiniCheck** (Tang, Laban & Durrett, EMNLP 2024): Formuliert die Aufgabe als „fact-checking on grounding documents“ („grounded factuality“).\[17\] Im Paper fasst das Benchmark 10 Datensätze aus geschlossenen und dokumentgestützten Settings zusammen, im GitHub-Repository bzw. auf dem Leaderboard später 11.\[13\]\[18\]\[19\] *Das ist ein Beispiel dafür, dass Literatur- und Artefaktversionen auseinanderlaufen.*
- [P] **Konsequenz:** Die Judge-Aufgabe der Arbeit entspricht der AIS- bzw. Grounded-Factuality-Formulierung, nicht der offenen Faktentreue („Ist die Aussage wahr?“).

### 3.2 Granularität, Aggregation und lange Texte

- [L] **SummaC** (Laban et al., TACL 10:163–177, 2022): Frühere NLI-Ansätze litten unter einem *Granularitäts-Mismatch*: NLI-Daten liegen auf Satzebene vor, Inkonsistenzerkennung auf Dokumentebene. SummaC segmentiert in Sätze und aggregiert die Satzpaar-Scores (SummaC_ZS über Maximum pro Spalte, SummaC_Conv über ein gelerntes Faltungsmodell). SummaC_Conv erreicht auf dem SummaC-Benchmark 74,4 % Balanced Accuracy. Für binäre Entscheidungen braucht es eine Schwelle.\[20\]\[21\]\[22\]
- [L] **AlignScore** (Zha et al., ACL 2023): Ein Alignment-Modell, trainiert auf 4,7 Mio. Beispielen aus 7 Aufgaben (NLI, QA, Paraphrase, Faktenprüfung, IR, semantische Ähnlichkeit, Zusammenfassung). Der Kontext wird in Chunks und die Behauptung in Sätze zerlegt. Pro Satz zählt der höchste Alignment-Score, und diese Werte werden gemittelt.\[23\]\[24\]\[25\] *Die Aggregationsregel ist also explizit dokumentiert.*
- [L] **FActScore** (Min et al., EMNLP 2023): Begründet die Zerlegung in „atomic facts“ damit, dass lange Generierungen „a mixture of supported and unsupported pieces of information“ enthalten, sodass binäre Urteile nicht ausreichen. Der Score ist der Anteil gestützter atomarer Fakten.\[26\]
- [L] **MiniCheck**: Explizite Claim-Zerlegung und Dekontextualisierung verbessern die Leistung weder bei MiniCheck noch bei GPT-4 auf LLM-AggreFact durchgängig.\[27\]
- [L] **AttributionBench** (Li et al., Findings ACL 2024): Selbst ein feinabgestimmtes GPT-3.5 erreicht im binären Setting laut den Autoren nur „around 80% macro-F1“; eine genauere Zahl nennt das Paper nicht, und die Fehleranalyse umfasst mehr als 300 Fehlerfälle. Zero-Shot-Leistung bei langer Evidenz liegt laut Projektseite bei etwa 60–70 %. Ein wichtiger Fehlertyp ist „fine-grained information insensitivity“. Etwa 26,8 % der analysierten Fehler gehen auf eine Diskrepanz zwischen der Information zurück, die das Modell sah (extrahierte Evidenz), und der, die Annotatoren sahen (ganze Webseite).
- [L] **RAGTruth** (Niu et al., ACL 2024): Annotationen auf Wortebene für RAG-Antworten, Evaluation auf Antwort- und Span-Ebene. Prompts und Antworten sind länger als in älteren Datensätzen.\[28\]
- [P] **Konsequenz:** Granularität, Kürzungsverhalten und Aggregationsregel sind eigene Vergleichskriterien (V5, V7). Ob Zerlegung hilft, ist laut Literatur nicht entschieden und muss offen bleiben. Bei der späteren Datenauswahl muss der Informationsstand der Referenzannotation zur Evidenz passen, die der Judge sieht (offene Entscheidung O3).

### 3.3 Prüfprinzipien, Zusatzanforderungen und Komplementarität

- [L] **QAFactEval** (Fabbri et al., NAACL 2022): Bei QA-basierten Metriken kommt es vor allem auf die Wahl der Komponenten an, besonders auf Fragegenerierung und Beantwortbarkeitsklassifikation. Die Kombination von QA- und Entailment-Signal (QAFactEval-NLI) bringt einen weiteren Zugewinn.\[29\]
- [L] **FactCC** (Kryściński et al., EMNLP 2020): Schwach überwachtes Modell, trainiert auf Daten aus regelbasierten Transformationen von Quelltextsätzen.\[30\]
- [L] **Entity-level Factual Consistency** (Nan et al., EACL 2021): Schlägt Metriken für die Konsistenz von Entitäten in Zusammenfassungen vor.\[31\]\[32\] Das ist ein Beispiel für ein Teilsignal zu *einem* Aspekt.
- [L] **SAFE** (Wei et al., NeurIPS 2024): Ein LLM-Agent zerlegt lange Antworten in Einzelfakten, macht sie eigenständig verständlich, prüft ihre Relevanz und bewertet jeden Fakt über Google-Suche.\[33\]\[34\] Auf rund 16.000 Fakten stimmt SAFE laut Wei et al. in 72 % der Fälle mit Crowd-Annotatoren überein; in einer Zufallsstichprobe von 100 Streitfällen lag SAFE in 76 % der Fälle richtig, bei mehr als 20-fach geringeren Kosten als menschliche Annotatoren. *Geprüft wird gegen das Web, nicht gegen die bereitgestellte Evidenz.*
- [L] **SelfCheckGPT** (Manakul et al., EMNLP 2023): Zero-Resource-Verfahren für Black-Box-Modelle, das *mehrere gesampelte Antworten* desselben Generators vergleicht. Es braucht keine externe Evidenz, aber zusätzliche Generierungen.\[35\]
- [L] **FActScore-Implementierung** (Angabe des KI-Ausgangsberichts, hier nicht unabhängig getestet): Die Originalimplementierung nutzt OpenAI-Modelle (InstructGPT text-davinci-003 für die Faktenzerlegung, gpt-3.5-turbo für die Prüfung).\[36\]\[37\] Ein Repository-Issue berichtet eine OpenAI-Abhängigkeit der dort diskutierten Variante; ob dies für eine aktuell gewählte Implementierung gilt, muss separat geprüft werden.\[38\] Dass die originale Pipeline wegen abgeschalteter Modelle nicht mehr exakt reproduzierbar ist, ist eine *Schlussfolgerung*, die nicht getestet wurde.
- [P] **Konsequenz:** Zusatzanforderungen (externe Suche, Generatorzugriff, Mehrfach-Sampling, proprietäre APIs) müssen als eigenes Merkmal (V6) erfasst werden. Evidenzfreie Signale verletzen das Prinzip „Evidenz bleibt Grundlage“ nicht automatisch, haben aber eine andere *Rolle*: Sie sind Hilfssignal und kein Unterstützungsurteil. Die Komplementarität aus TRUE und QAFactEval stützt die Idee, mehrere Prüfprinzipien zu kombinieren. Sie wurde aber auf Zusammenfassungs-Benchmarks gemessen und gilt nicht automatisch für die Daten der Arbeit.

### 3.4 Scores, Kalibrierung, Judges, Kontamination

- [L] **Guo et al.** (ICML 2017, PMLR 70:1321–1330): Moderne neuronale Netze sind schlecht kalibriert. Temperature Scaling, eine Variante von Platt Scaling mit einem einzigen Parameter, ist eine wirksame nachträgliche Korrektur.\[39\]\[40\]\[41\]\[42\]
- [L] **MiniCheck** berichtet Ergebnisse auf LLM-AggreFact getrennt *ohne* und *mit* Schwellenwert-Tuning auf Validierungsdaten.\[43\] Der Score allein legt also noch keine Entscheidung fest.
- [L] **Zheng et al.** (NeurIPS 2023, Datasets & Benchmarks): LLM-Judges zeigen Positions-, Längen- und Selbstbevorzugungs-Bias. Auf MT-Bench (ohne Unentschieden) stimmt GPT-4 im paarweisen Vergleich zu 85 % mit menschlichen Experten überein, mehr als die Übereinstimmung der Menschen untereinander (81 %). In einem Stresstest mit vertauschter Reihenfolge war GPT-4 im Standardprompt nur in 65,0 % der Fälle konsistent (30,0 % zugunsten der ersten Position; Claude-v1 23,8 %, GPT-3.5 46,2 %); ein Few-Shot-Prompt hob GPT-4 auf 77,5 %.
- [L] **Sainz et al.** (Findings EMNLP 2023): Positionspapier, das Stufen von Datenkontamination definiert und fordert, Kontamination für jedes Benchmark zu messen.\[44\]
- [L] **LLM-AggreFact (Hugging Face, Update 08.09.2024)**: Ein zufälliger Teil des RAGTruth-Trainingssets wurde in das Validierungsset des Benchmarks übernommen.\[19\] *Das ist ein konkretes Beispiel dafür, wie Datensatzgrenzen zwischen Verifier-Training, Benchmark und eigener Evaluation verschwimmen können.*
- [L] **DPO** (Rafailov et al., NeurIPS 2023): Optimiert direkt auf Präferenzpaaren, ohne explizites Reward-Modell, ausgehend von einem SFT-Modell.\[45\]

**Im Ausgangsbericht angegebener Publikationsstatus – vor Verwendung selbst zu bestätigen**

| Arbeit | Begutachtete Veröffentlichung | Nachweis |
|---|---|---|
| Rashkin et al. (AIS) | Computational Linguistics 49(4), 2023 | ACL Anthology 2023.cl-4.2\[46\] |
| Honovich et al. (TRUE) | NAACL 2022 | ACL Anthology 2022.naacl-main.287\[47\]\[48\] |
| Laban et al. (SummaC) | TACL 10, 2022 | DOI 10.1162/tacl_a_00453\[49\] |
| Kryściński et al. (FactCC) | EMNLP 2020 | ACL Anthology 2020.emnlp-main.750\[50\] |
| Nan et al. (Entity-level) | EACL 2021 | ACL Anthology 2021.eacl-main.235\[51\] |
| Fabbri et al. (QAFactEval) | NAACL 2022 | ACL Anthology 2022.naacl-main.187\[52\] |
| Zha et al. (AlignScore) | ACL 2023 | ACL Anthology 2023.acl-long.634\[53\] |
| Min et al. (FActScore) | EMNLP 2023 | ACL Anthology 2023.emnlp-main.741\[54\] |
| Manakul et al. (SelfCheckGPT) | EMNLP 2023 | ACL Anthology 2023.emnlp-main.557\[55\] |
| Tang et al. (MiniCheck/LLM-AggreFact) | EMNLP 2024 | ACL Anthology 2024.emnlp-main.499\[56\] |
| Niu et al. (RAGTruth) | ACL 2024 | ACL Anthology 2024.acl-long.585; DBLP\[57\]\[58\] |
| Li et al. (AttributionBench) | Findings of ACL 2024 | ACL Anthology 2024.findings-acl.886\[59\] |
| Wei et al. (SAFE) | NeurIPS 2024 | NeurIPS-Proceedings; ACM DL\[34\]\[60\] |
| Zheng et al. (LLM-as-a-Judge) | NeurIPS 2023 (Datasets & Benchmarks) | NeurIPS-Proceedings\[61\] |
| Rafailov et al. (DPO) | NeurIPS 2023 | NeurIPS-Proceedings\[45\] |
| Guo et al. (Kalibrierung) | ICML 2017 | PMLR 70\[39\] |
| Sainz et al. (Kontamination) | Findings of EMNLP 2023 | ACL Anthology 2023.findings-emnlp.722; DBLP\[62\] |
| Ji et al. (Halluzinations-Survey) | ACM Computing Surveys 55(12), 2023 | DOI 10.1145/3571730\[63\] |
| Page et al. (PRISMA 2020) | BMJ 2021;372:n71 | PubMed 33782057\[1\] |
| Tricco et al. (PRISMA-ScR) | Ann Intern Med 2018;169(7):467–473 | DOI 10.7326/M18-0850\[8\] |
| Garritty et al. (Cochrane RR) | J Clin Epidemiol 2021;130:13–22 | DOI 10.1016/j.jclinepi.2020.10.007\[3\] |
| Wohlin (Snowballing) | EASE 2014 | DOI 10.1145/2601248.2601268 |
| Kitchenham & Charters | **nicht peer-reviewt** (Technical Report EBSE-2007-01) | Keele/Durham |

---

## 4. Begriffe und Abgrenzungen (Arbeitsschritt B)

| Unterscheidung | Kurzerläuterung | Konsequenz für die Auswahl |
|---|---|---|
| **Faktische Wahrheit vs. Unterstützung durch Evidenz** | Wahrheit bezieht sich auf die Welt. Unterstützung (Attribution, Grounding) bezieht sich darauf, ob die *bereitgestellte* Evidenz die Aussage trägt (AIS). Eine wahre Aussage kann ungestützt sein. SAFE prüft gegen das Web und misst damit eher Wahrheit; MiniCheck prüft gegen Grounding-Dokumente. | [P] Für jeden Kandidaten wird erfasst, *wogegen* er prüft. Signale, die nicht gegen die bereitgestellte Evidenz prüfen, gelten nur als Hilfssignal, nie als Unterstützungsurteil. |
| **Direkte Unterstützungsprüfung vs. Hilfssignal** | Ein direkter Prüfer liefert ein Urteil „Evidenz stützt Text“ (z. B. NLI-, Alignment-, QA-basierte Verifier). Ein Hilfssignal liefert einen Hinweis auf einen Teilaspekt (z. B. Entitäten, Zahlen, Daten, semantische Ähnlichkeit, Sampling-Konsistenz), aber kein vollständiges Urteil. | [P] Beide sind zulässig, haben aber unterschiedliche Rollen. Ein Hilfssignal wird nicht daran gemessen, ob es allein ein gutes Gesamturteil liefert. |
| **Prüfaspekt vs. Fehlerprofil** | Der *Aspekt* ist das, was geprüft wird. Das *Fehlerprofil* beschreibt, wo ein Verfahren falsch liegt (z. B. bei langer Evidenz oder feinen Details laut AttributionBench). Gleicher Aspekt bedeutet nicht gleiche Fehler und umgekehrt. | [P] Den Aspekt kann man oft aus dem Paper ablesen (V1). Fehlerprofile und ihre Überschneidung (V3) lassen sich meist erst empirisch messen. Unterschiedliche Modellnamen oder Architekturen sind *kein* Nachweis unterschiedlicher Fehlerprofile. |
| **Gesamtbewertung vs. Bestandteilprüfung** | Der Judge bewertet die ganze Antwort. Verifier arbeiten oft auf Satz-, Claim- oder Span-Ebene (SummaC, AlignScore, FActScore, RAGTruth). Der Schritt zum Gesamturteil ist eine eigene Entscheidung (Maximum, Minimum, Mittelwert, Anteil, gelernte Aggregation). | [P] Ausgabeebene und eingebaute Aggregation werden erfasst (V7). Lokale Signale müssen so übergeben werden können, dass ihr Bezug zu Textstellen erhalten bleibt. |
| **Score vs. kalibrierte Wahrscheinlichkeit** | Ein Score hat eine verfahrensspezifische Bedeutung. Kalibrierung bezieht sich hier auf als Wahrscheinlichkeiten interpretierte Ausgaben, deren Werte mit beobachteten Häufigkeiten übereinstimmen sollen. Eine Ähnlichkeit, ein Zählwert oder ein Anteil gestützter Fakten ist nicht automatisch eine Unterstützungswahrscheinlichkeit. | [P] P4 erfasst die Bedeutung aller Signale. V12 erfasst Kalibrierung nur, wenn eine Wahrscheinlichkeitsinterpretation vorgesehen ist. Nicht berichtete Kalibrierung bedeutet unbekannten Status, nicht nachgewiesene Fehlkalibrierung. |
| **Verfahren vs. Implementierung/Modellversion** | Ein Verfahren kann mehrere Implementierungen, Checkpoints und Lizenzen haben. Beispiel MiniCheck: Code unter Apache-2.0, kleinere Checkpoints unter MIT, Bespoke-MiniCheck-7B unter CC BY-NC 4.0.\[18\]\[65\]\[66\] Auch Benchmarks ändern sich (LLM-AggreFact: 10 bzw. 11 Datensätze).\[13\]\[18\] | [P] Getrennte Kennungen für *Verfahren* und *Implementierung*. P2 (Peer Review) gilt für das Verfahren, P3 (Code und Gewichte) für die konkrete Implementierung. |

---

## 5. Das Auswahlprotokoll (zusammenhängend)

### 5.1 Zweck und Status
Das Protokoll regelt, wie Kandidaten für Verifier und Prüfsignale gesucht, beschrieben, geprüft und in einen *Kandidatenpool* aufgenommen werden. Es trifft **keine** endgültige Auswahl und legt **kein** Ensemble fest. Die fünf Pflichtkriterien P1–P5 sind **projektspezifische Auswahlentscheidungen** des Autors und keine allgemeinen Anforderungen an Masterarbeiten oder an Verifier-Forschung.

### 5.2 Geltungsbereich (festgelegt)
- Englischsprachige vollständige LLM-Antworten und englischsprachige textuelle Evidenz.
- Der Judge bewertet auch lange Antworten mit mehreren prüfbaren Aussagen als Ganzes.
- Kandidaten dürfen auf Dokument-, Antwort-, Satz-, Claim- oder Detailebene arbeiten. Ihre Ausgabeskala muss nicht der des Judges entsprechen.
- Zielurteil: bevorzugt abgestuft (vollständig, teilweise, nicht gestützt). Fallback ist binär (vollständig vs. nicht vollständig gestützt), wenn die Referenzannotationen keine belastbare Abstufung erlauben.
- Zulässige Kandidatentypen: vollständige Verifikationsmodelle, spezialisierte Einzelsignale, regelbasierte oder deterministische Prüfungen und ergänzende Hinweise ohne vollständiges Urteil. Familienstruktur und Anzahl der Bestandteile werden *nicht* vorab festgelegt.

### 5.3 Offen gehaltene Rahmenbedingungen (nicht festgelegt)
Antwortlänge, Evidenzlänge, Datenbasis, Rechenbudget und Hardware, Budget für kostenpflichtige APIs sowie die konkrete Entscheidung über den binären Fallback. Für diese Punkte sammelt das Protokoll *Merkmale* (z. B. maximale Eingabelänge, Speicherbedarf), legt aber *keine Grenzwerte* fest. Verbindliche Grenzen werden nach Klärung der jeweils relevanten Rahmenbedingung per Protokolländerung eingetragen (Abschnitt 9).

### 5.4 Beschreibungsschema je Kandidat (Methodenkarte)
Jeder Kandidat erhält eine Karte mit getrennten Feldern. So bleiben die in der Aufgabenstellung geforderten Unterscheidungen erhalten:

1. **Verfahrens-ID / Implementierungs-ID** (getrennt), Publikation(en), Versionen, Repository mit Commit, Checkpoint, Lizenz.
2. **Prüfprinzip**: Wie wird geprüft? Freitext aus dem Paper, z. B. Entailment-Klassifikation, Alignment-Regression, Frage-Antwort-Abgleich, Abgleich mit externer Suche, Konsistenz über Samples, String- oder Wertvergleich, Embedding-Ähnlichkeit. *Keine vorgegebene Liste*: Die Kategorien entstehen induktiv aus den gesichteten Arbeiten.
3. **Prüfbezug**: gegen bereitgestellte Evidenz, externe Quelle, Modellwissen oder Generator-Samples.
4. **Inhaltlicher Aspekt**: was geprüft wird (Gesamtaussage, Entitäten, Zahlen, Datumsangaben, Relationen, Negation …).
5. **Verarbeitungsschritte**: z. B. Segmentierung, Claim-Zerlegung, Dekontextualisierung, Retrieval innerhalb der Evidenz, Fragegenerierung, Entitätserkennung, Normalisierung von Zahlen und Daten, Aggregation. Für jeden Schritt wird notiert, ob er selbst ein Modell oder eine API braucht.
6. **Ausgabe**: Typ (Label, Score, Span, Begründungstext), Ebene, Wertebereich, dokumentierte Bedeutung, Schwelle bzw. Kalibrierung.
7. **Mögliche Rolle im Gesamtsystem**: direkte Unterstützungsprüfung, Teilaspekt-Signal, Lokalisierungshilfe (welche Stelle?), Unsicherheits- oder Plausibilitätshinweis. Mehrfachnennung ist möglich, die Rolle ist vorläufig.
8. **Zusatzanforderungen** (Pflichtfeld, nie leer lassen): Frage/Prompt, Referenzantwort, weitere Generierungen, Generatorzugriff, Logits oder interne Zustände, externe Suche, proprietäre API, Spezialhardware. Jeweils mit „ja / nein / ungeprüft“.
9. **Kriterienbefunde:** P1–P5 mit Erfüllungsstatus und Nachweisstelle; V1–V12 mit Merkmalsbeschreibung, Quelle und Prüfstatus. Eigene empirische Befunde dürfen zunächst offen bleiben.

### 5.5 Statuscodes und Nachweise

Für Pflichtkriterien gilt:
- **E** = erfüllt; Nachweis und Fundstelle sind dokumentiert.
- **N** = nachweislich nicht erfüllt; ein konkreter Widerspruch zum Kriterium ist dokumentiert.
- **U** = ungeprüft; die Prüfung steht noch aus.
- **K** = geprüft, aber nicht geklärt; der erforderliche Nachweis fehlt, ist nicht zugänglich oder widersprüchlich.

Nicht gefundener Code oder eine nicht gefundene begutachtete Veröffentlichung ergeben nach dokumentierter Suche zunächst **K**. Ein erfolgloser Suchversuch belegt nicht, dass Code oder Veröffentlichung grundsätzlich nicht existieren. Ein Kontaktversuch kann helfen, ist aber keine Voraussetzung für K.

Für nicht anwendbare **Teilanforderungen** wird **n/a** mit Begründung verwendet, etwa für Modellgewichte bei einer rein regelbasierten Prüfung. Dadurch entfällt nicht das Pflichtkriterium verfügbaren Anwendungscodes. P1–P5 werden insgesamt jeweils mit E, N, U oder K bewertet.

Für Vergleichskriterien werden Merkmalswert oder qualitative Beschreibung, Quelle, Prüfdatum und Prüfstatus festgehalten. Eine pauschale Bewertung als erfüllt bzw. nicht erfüllt ist dafür nicht erforderlich. Fehlende empirische Befunde werden ausdrücklich als offen gekennzeichnet.

**Stichtagsregel:** Für einen abgeschlossenen Auswahlstand werden nur Kandidaten mit nachgewiesenen Pflichtkriterien in den bestätigten Pool aufgenommen. Fehlt am dokumentierten Stichtag ein Nachweis, bleibt der Kandidat zurückgestellt bzw. für diesen Auswahlstand nicht aufgenommen – mit dem Grund „Pflichtnachweis bis zum Stichtag nicht erbracht“. Dies ist keine Behauptung, das Kriterium sei nachweislich nicht erfüllt. Eine spätere Wiederaufnahme bleibt möglich.

---

## 6. Operationalisierte Kriterientabelle (Arbeitsschritt C)

Spalte „Prüfbar“: **D** = dokumentbasiert, anhand von Literatur, Repository oder dokumentierten Bedingungen prüfbar; **EMP** = empirisch zu prüfen; **D+EMP** = beides. Diese Angaben sind von den Erfüllungsstatus E/N/U/K zu unterscheiden.

### 6.1 Pflichtkriterien (projektspezifische Auswahlentscheidungen)

| Kennung | Kriterium (überprüfbare Formulierung) | Typ | Begründung für die RQs | Benötigter Nachweis | Zeitpunkt | Prüfbar | Umgang mit fehlenden Informationen |
|---|---|---|---|---|---|---|---|
| **P1** | **Aufgabenbezug:** Direkte Verifier prüfen die Unterstützung einer Antwort oder eines Bestandteils durch die bereitgestellte Evidenz. Ergänzende Signale dürfen ohne eigenen Evidenzzugriff arbeiten, sofern ihr plausibler Beitrag zur evidenzgebundenen Beurteilung ausdrücklich begründet wird. Ihr tatsächlicher Zusatznutzen wird nicht vorweggenommen. | Pflicht | Verbindet den Kandidaten mit RQ1–RQ4 und trennt Unterstützungsurteile von Hilfssignalen. | Aufgaben- bzw. Methodendefinition und projektbezogene Rollenbeschreibung. Bei Hilfssignalen: begründete Nutzenhypothese und Benennung dessen, was das Signal nicht nachweist. | Stufe 1, bestätigt in Stufe 2 | D | Unklarer Abstract: weiter zur Volltextprüfung. Bleibt die Aufgabenpassung unklar: K und zurückstellen. |
| **P2** | **Wissenschaftliche Grundlage:** Eine Originalarbeit beschreibt das Verfahren oder die zugrunde liegende Methode und ist nachweislich begutachtet veröffentlicht. Ein Preprint allein genügt nicht. Einfache Prüfsignale benötigen eine nachvollziehbare methodische Grundlage und eine benannte konkrete Implementierung. | Pflicht | Projektspezifischer Nachweis der wissenschaftlichen Grundlage; Peer Review ersetzt keine Prüfung der Aufgabenpassung oder Ergebnisqualität. | Offizielle Proceedings, nachgewiesene Annahmeentscheidung oder Verlagsseite mit überprüftem Begutachtungsverfahren. DBLP und DOI helfen beim Auffinden, belegen den Review-Status aber nicht allein. Venue-Typ und konkrete Fassung dokumentieren. | Stufe 2 | D | Aktiv nach veröffentlichter Fassung suchen. Kein Nachweis gefunden oder Review-Status unklar: K. Am Auswahlstichtag gegebenenfalls nicht aufnehmen, ohne das Fehlen einer Veröffentlichung zu behaupten. |
| **P3** | **Verfügbarer Code:** Öffentlich zugänglicher Anwendungscode ist vorhanden. Falls Gewichte benötigt werden, sind sie tatsächlich zugänglich oder über ein dokumentiertes Verfahren erhältlich. Ein angekündigter Release genügt nicht als Verfügbarkeitsnachweis. | Pflicht | Konkrete Implementierung der später zu erzeugenden Signale. Technische Lauffähigkeit wird separat bestätigt. | Repository mit Commit bzw. Tag, Gewichte und Zugriffsdatum. Dokumentprüfung für den vorläufigen Literaturpool; Ladetest erst bei aussichtsreichen Kandidaten. | Dokumentprüfung in Stufe 2/3; später technischer Test | D+EMP | Paper, Projektseite und offizielle Repositories bzw. Hubs prüfen. Kein Nachweis, nur „auf Anfrage“ oder ungeklärter Zugang: K. Bestätigter prinzipieller Zugangsausschluss im Projekt: N. |
| **P4** | **Interpretierbare Ausgaben:** Dokumentiert sind Bezugseinheit, Ausgabetyp, Wertebereich bzw. mögliche Kategorien und verfahrensspezifische Bedeutung. Eine Richtung wird angegeben, soweit sinnvoll. Ein Hilfssignal muss keine monotone Skala der Gesamtunterstützung darstellen. | Pflicht | RQ2 benötigt nachvollziehbare Signalbedeutungen. Gleichheit der Ausgabeskalen oder eine Wahrscheinlichkeitsinterpretation werden nicht verlangt. | Methodenteil, README oder dokumentierte Code-Fundstelle; spätere Prüfung an tatsächlichen Ausgaben. | Stufe 2; Bestätigung in Stufe 3 | D+EMP | Bedeutung nur aus Code ableitbar: mit Fundstelle dokumentieren. Unklar: K. |
| **P5** | **Einbindbarkeit:** Alle notwendigen Eingaben können im gewählten Projektaufbau bereitgestellt und Ausgaben dem Judge übergeben werden. Zusatzanforderungen werden einzeln erfasst. Verfahrensversion, Evidenzzugriff und mögliche externe Informationen bleiben nachvollziehbar. | Pflicht | Machbarkeit und interpretierbare Vergleiche für RQ1–RQ4. | Eingaben aus Paper und Code; Abgleich mit dem aktuellen Projektaufbau. | Stufe 2 vorläufig; Stufe 3 technisch bestätigt | D+EMP | Offene Hardware, API- oder Generatorzugriffsentscheidung: K mit Bedingung für die Klärung. N erst bei bestätigter Unvereinbarkeit mit einer festgelegten Projektbedingung. |

### 6.2 Vergleichskriterien (beschreibend, keine Punktwerte)

| Kennung | Kriterium (überprüfbare Formulierung) | Typ | Begründung für die RQs | Benötigter Nachweis | Zeitpunkt | Prüfbar | Umgang mit fehlenden Informationen |
|---|---|---|---|---|---|---|---|
| **V1** | **Prüfaspekt und Prüfprinzip:** Welche(r) inhaltliche(n) Aspekt(e) prüft das Verfahren, nach welchem Prinzip und gegen welchen Bezug (Abschnitt 5.4, Felder 2–4)? | Vergleich | Grundlage, um Abdeckung und Redundanz im späteren Ensemble zu diskutieren (RQ1). | Methodenteil, Beispiele im Paper. | Stufe 2 | D | „Nicht spezifiziert“ eintragen. Nicht raten. |
| **V2** | **Zusätzlicher Beitrag:** Welche für den Judge nutzbare Information oder Aufbereitung liefert das Signal im Vergleich zu Evidenz und Antwort allein sowie zu anderen Kandidaten? | Vergleich | RQ1 untersucht den tatsächlichen Nutzen. Auch eine berechnete Darstellung derselben Evidenz kann deren Verarbeitung erleichtern; ein Nutzen wird nicht vorausgesetzt. | Literaturseitige Hypothese mit Begründung; später kontrollierte Vergleiche und Ablationen auf Entwicklungsdaten. Korrelationen allein belegen keinen Nutzen für den Judge. | Hypothese in Stufe 2; spätere Messung | D (Hypothese), EMP (Nachweis) | Bis zur Messung als Hypothese kennzeichnen. Benchmarkrang ersetzt den Nachweis nicht. |
| **V3** | **Fehlerprofil:** In welchen Fallgruppen irrt das Verfahren laut Paper oder Folgearbeiten, und wie überschneiden sich seine Fehler mit anderen Kandidaten? | Vergleich | Hilft bei der Untersuchung von Ergänzung, Redundanz und Robustheit in RQ1 und RQ4. Ein anderes Prüfprinzip allein belegt keine günstige Fehlerkombination. | Publizierte Fehleranalysen; später gemeinsame Entwicklungsdaten und passende fallbezogene Auswertung. Ein Hilfssignal wird dabei gemäß seiner Rolle bewertet. | Stufe 2 und später empirisch | D+EMP | Fehlende Fehleranalyse als nicht berichtet kennzeichnen. Modellnamen oder Architekturen ersetzen keinen Nachweis. |
| **V4** | **Bekannte Einschränkungen:** Welche Grenzen nennen Autoren oder Folgearbeiten (Domäne, Texttyp, Sprache, Länge, adversariale Anfälligkeit)? | Vergleich | Relevant für Datensatz- und Domänenwechsel (RQ4). | Abschnitt „Limitations“, Folgearbeiten (Vorwärts-Snowballing). | Stufe 2 | D | „Nicht berichtet“ ≠ „keine Einschränkungen“. Das wird ausdrücklich so vermerkt. |
| **V5** | **Textlänge und Kürzung:** Maximale Eingabelänge (Tokens) für Evidenz und Antwort. Verhalten bei Überschreitung (Abschneiden, Chunking, Fensterung) und ob dieses Verhalten dokumentiert ist. | Vergleich | Lange Antworten sind eine festgelegte Anforderung. Stilles Abschneiden kann Signale systematisch verfälschen (vgl. AttributionBench: schwächere Leistung bei langer Evidenz). | Modellkonfiguration, Code, Paper. Später ein Test mit Eingaben über der Grenze. | Stufe 3 | D+EMP | Grenze unbekannt: im Code ermitteln. Verhalten unbekannt: empirisch testen, bis dahin K. |
| **V6** | **Zusätzliche Eingabeanforderungen:** Braucht das Verfahren Frage bzw. Prompt, Referenzantwort, weitere Generierungen, Generatorzugriff, Logits oder interne Zustände, externe Suche oder proprietäre APIs? | Vergleich (speist P5) | Solche Anforderungen dürfen nicht stillschweigend als verfügbar gelten. Sie beeinflussen Machbarkeit und Vergleichbarkeit (z. B. SelfCheckGPT: Samples; SAFE: Websuche; mögliche API-Abhängigkeiten der gewählten FActScore-Implementierung). | Paper, README, Code. | Stufe 2/3 | D | Jede Anforderung einzeln „ja / nein / ungeprüft“. Ungeklärte notwendige Eingaben verhindern die technische Bestätigung von P5; ein ausdrücklich vorläufiger Literatureintrag bleibt möglich. |
| **V7** | **Granularität und Aggregation:** Auf welcher Ebene entstehen lokale Ergebnisse, und wie werden sie (falls überhaupt) zu einem Gesamtwert zusammengeführt? Ist die Regel dokumentiert (z. B. Maximum pro Satz und Mittelwert bei AlignScore; Anteil gestützter Fakten bei FActScore)? | Vergleich | Der Judge bewertet ganze Antworten. Die Aggregation entscheidet, ob einzelne ungestützte Aussagen sichtbar bleiben (abgestufte Bewertung, RQ2). | Methodenteil, Code. | Stufe 2/3 | D | Fehlt eine Aggregation: vermerken, dass sie projektseitig festzulegen ist. Lokale Rohwerte werden aufbewahrt. |
| **V8** | **Ressourcenbedarf:** Parameterzahl, GPU-Speicher, Laufzeit pro Beispiel oder Tokenkosten, Zahl der Modellaufrufe pro Antwort. | Vergleich | Das Rechenbudget ist offen. Signale müssen für SFT- und DPO-Datensätze in großer Zahl erzeugt werden. | Paper (z. B. MiniCheck: GPT-4-Niveau bei 400-fach geringeren Kosten, MiniCheck-FT5 mit 770 Mio. Parametern), Modellkarte, eigener Kurztest. | Stufe 3 | D+EMP | Nur Herstellerangaben: als solche kennzeichnen. Eigene Messung mit Hardware-Angabe. |
| **V9** | **Nutzungsbedingungen:** Bedingungen von Code, Gewichten, relevanten Daten und APIs dokumentieren. Passen sie zur konkret geplanten Verwendung und gegebenenfalls Veröffentlichung? | Vergleich; kann nach dokumentierter Klärung die Einbindbarkeit begrenzen | Verfügbarkeit und Erlaubnis der konkreten Nutzung sind getrennt zu prüfen. Eine nichtkommerzielle Bedingung ist nicht automatisch ein Ausschluss für eine Masterarbeit. | Primäre LICENSE-Datei, Modellkarte und offizielle Bedingungen mit Version und Datum. | Stufe 3 | D | Fehlende oder unklare Bedingungen: K hinsichtlich der Nutzbarkeit, bei Bedarf zuständige Ansprechperson einbeziehen. Keine pauschale Nutzungserlaubnis unterstellen. |
| **V10** | **Reproduzierbarkeit:** Sind Commit, Checkpoint, Konfiguration und Eingabeaufbereitung festgehalten? Wie stark schwanken Ausgaben bei Wiederholung? Welche Dienste können sich ändern? | Vergleich | Vergleichbare Erzeugung der Ausgangssignale über Trainings- und Evaluationsstufen; gezielte Score-Interventionen werden separat dokumentiert. Stochastische Verfahren werden nicht pauschal ausgeschlossen. | Repository, Konfiguration und später Wiederholungsläufe. | Stufe 3; später empirisch | D+EMP | API-Version und Datum protokollieren, Ausgaben speichern und verbleibende Unsicherheit berichten. |
| **V11** | **Trainingsdaten und Überschneidungen:** Dokumentieren, welche Verifier-Trainings-, Kalibrierungs- oder Entwicklungsdaten sich mit (a) Judge-Trainingsdaten, (b) Judge-Entwicklungsdaten und (c) abschließenden Testdaten überschneiden. Art und Einheit der Überlappung angeben. | Vergleich; evaluierungsspezifische Konsequenzen | Diese Fälle sind nicht gleichzusetzen. Besonders Überschneidungen mit abschließenden Testdaten können Aussagen über unabhängige Generalisierung beeinträchtigen. Eine Überschneidung mit Judge-Trainingsdaten ist kein automatischer Ausschluss. | Dokumentierte Datenherkunft und Splits; später Abgleich von Beispielen bzw. Dokumenten, soweit möglich. | Stufe 2; nach Datenwahl genauer prüfen | D+EMP | Unbekannte Verifier-Trainingsdaten als unbekannt markieren. Fehlende Nachweise bedeuten weder Überlappungsfreiheit noch bestätigte Kontamination. Nach Befund folgen passende Datentrennung, separate Auswertung, eingeschränkte Schlussfolgerungen oder begründeter Verzicht auf eine konkrete Evaluation. Kein pauschaler Ausschluss jeder Überlappung. |
| **V12** | **Score-Semantik, Schwellen und gegebenenfalls Kalibrierung:** Beschreiben, ob die Ausgabe Ähnlichkeit, Zählwert, Anteil, Klassifikationsscore oder Wahrscheinlichkeit darstellt und wie Schwellen festgelegt wurden. Kalibrierung wird nur für eine vorgesehene Wahrscheinlichkeitsinterpretation bewertet. | Vergleich | RQ2 benötigt korrekte Signalinterpretation. Für RQ4 können Verteilungsverschiebungen relevant sein. Nicht jedes Signal benötigt eine Wahrscheinlichkeitskalibrierung. | Paper und Code; bei Wahrscheinlichkeiten später geeignete Kalibrierungsauswertung auf Entwicklungsdaten. | Stufe 2; gegebenenfalls später empirisch | D+EMP | Nicht berichtet: Kalibrierungsstatus unbekannt. Nicht als nachgewiesen unkalibriert bezeichnen. Für reine Ähnlichkeits- oder regelbasierte Signale ist Wahrscheinlichkeitskalibrierung zunächst n/a, sofern keine entsprechende Abbildung eingeführt wird. |

**Keine hinreichende Auswahlbegründung [P]:** Benchmarkrang oder Zitationszahl allein sowie unterschiedliche Modellnamen, Architekturen oder Familien als vermeintlicher Nachweis für Komplementarität. Aussagekräftige Evaluationsergebnisse werden weiterhin mit ihrem jeweiligen Aufgaben- und Datenbezug berücksichtigt.

---

## 7. Ein- und Ausschlussverfahren (Arbeitsschritt D)

### Stufe 0 – Deduplizierung und Versionszuordnung
- Echte Dubletten und Publikationsversionen derselben Arbeit werden zusammengeführt; Quellen und Versionsbeziehungen bleiben erhalten. Bevorzugte Referenz ist die einschlägige begutachtete Fassung.
- Verschiedene Verfahren bleiben getrennte Kandidaten, auch wenn sie dasselbe Prüfprinzip oder dieselbe Methodenfamilie verwenden. Folgearbeiten werden nicht allein wegen eines gemeinsamen Grundprinzips zusammengelegt. Die Abgrenzung wird anhand der konkreten Methode dokumentiert.
- Implementierungen, Checkpoints und Backbones werden einem Verfahren zugeordnet und erhalten eigene Implementierungs-IDs, soweit ihre Unterschiede für den Vergleich relevant sind.
- Benchmarks und Datensätze werden getrennt als Ressourcen geführt.

### Stufe 1 – Erste Relevanzprüfung
- Geprüft werden der mögliche Aufgabenbezug P1 und Hinweise auf die Verarbeitung englischsprachiger Antworten und Evidenz. Gemeint ist die unterstützte Eingabesprache, nicht die Publikationssprache des Papers.
- Status: weiter, ausgeschlossen mit belegtem Grund oder unklar und deshalb weiter zur Volltextprüfung.
- Eine zweite Sichtung einer vereinbarten Stichprobe ist optional. Wird sie durchgeführt, werden Umfang, Verfahren und Ergebnis dokumentiert. Eine feste Quote oder ein Kappa-Nachweis wird nicht vorausgesetzt.

### Stufe 2 – Volltext- und Dokumentprüfung
- P1, P2 und P4 prüfen; P5 unter den bisher bekannten Projektbedingungen vorläufig bewerten. Die dokumentierte Verfügbarkeit von Anwendungscode und Gewichten für P3 erfassen.
- Methodenkarte und dokumentbasierte Vergleichsmerkmale ausfüllen. Zusatzanforderungen einzeln als vorhanden, nicht erforderlich oder ungeprüft erfassen.
- Papierseitig geeignete Verfahren kommen in einen **vorläufigen Literaturpool**. Technische Lauffähigkeit und endgültige Einbindbarkeit sind damit noch nicht bestätigt. Fehlende Hardware verhindert diese erste Sichtung nicht.
- Empirische Vergleichskriterien dürfen ausdrücklich offen bleiben. Ein vielversprechender Kandidat wird nicht allein wegen fehlender eigener Pilotmessungen ausgeschlossen.

### Stufe 3 – Technische Prüfung aussichtsreicher Kandidaten
- Ladetests werden erst für die nach Literatur- und Dokumentprüfung aussichtsreichen Kandidaten durchgeführt, sobald die nötigen Ressourcen verfügbar sind. Das Protokoll verlangt keinen Testlauf aller gefundenen Verfahren.
- P3 und P5 an der gewählten Implementierung bestätigen, Bedingungen dokumentieren und P4 an realen Ausgaben prüfen.
- Ein kleiner Funktionstest umfasst passende kurze und längere Eingaben; die Beispiele werden dokumentiert. Er belegt noch keine Verifikationsqualität oder Robustheit.
- Version, Checkpoint, Konfiguration, Umgebung sowie grobe Laufzeit- und Speicherangaben festhalten. Offene Ressourcenentscheidungen führen zu Zurückstellung, nicht automatisch zur Ablehnung.

### Stufe 4 – Entscheidung und Auswahlstand
| Entscheidung | Bedingung |
|---|---|
| **Vorläufiger Literaturpool** | Aufgabenpassung und dokumentierte Eignung erscheinen begründet. Status und noch fehlende Pflichtnachweise bzw. technische Tests sind sichtbar. |
| **Technisch bestätigter Kandidatenpool** | P1–P5 sind insgesamt E. Nicht anwendbare Teilanforderungen sind begründet. Technische Prüfung ist dokumentiert; empirischer Zusatznutzen darf noch offen sein. |
| **Zurückstellung** | Ein Pflichtnachweis oder eine Projektbedingung ist U/K. Grund, Datum und Bedingung für eine erneute Prüfung sind dokumentiert. |
| **Ablehnung** | Ein Pflichtkriterium ist N; Nachweis und Datum sind dokumentiert. |
| **Nicht aufgenommen im Auswahlstand** | Bis zum dokumentierten Stichtag fehlt ein Pflichtnachweis. Als Grund wird das Fehlen des Nachweises genannt; es wird keine Nichterfüllung behauptet. |

**Regeln:**
- Unbekanntes ist weder als erfüllt noch als widerlegt zu behandeln.
- Vergleichskriterien führen nicht automatisch zur Ablehnung. Wird ein praktischer Grenzwert verbindlich, erfolgt dies als begründete Protokolländerung und wird auf alle betroffenen Kandidaten angewendet.
- Die Aufnahme in einen Pool bedeutet keine Aufnahme ins Ensemble. Diese spätere Entscheidung verbindet Aufgabenabdeckung und Machbarkeit mit empirischen Befunden auf Entwicklungsdaten.
- Abschließende Testdaten werden nicht zur Kandidatenwahl, Schwellenabstimmung oder Ensemble-Optimierung genutzt.

---

### Flussdokumentation
[M] Pro Stufe werden betrachtete Kandidaten, Entscheidungen und Gründe dokumentiert. Suchtreffer aus unterschiedlichen Fundwegen werden gekennzeichnet und vor der Gesamtzählung dedupliziert. Ein Flussdiagramm ist optional. Angegeben werden nur tatsächlich protokollierte Such- und Prüfschritte; eine geschätzte Gesamttrefferzahl einer Suchmaschine ist keine Zahl selbst gesichteter Arbeiten.

---

## 8. Offene Entscheidungen und ihre Bedeutung

| Nr. | Offene Entscheidung | Bedeutung für die spätere Auswahl |
|---|---|---|
| O1 | **Datenbasis** (welche Benchmarks bzw. Datensätze für SFT, DPO und Evaluation) | Bestimmt V11 (Überlappung), Textlängen (V5) und ob eine abgestufte Bewertung möglich ist. Ohne O1 lässt sich V11 nur literaturseitig prüfen. |
| O2 | **Genaue Definition des abgestuften Zielurteils**; alternativ binärer Fallback | Die Präferenz für Abstufung steht fest. Ob und wie sie umgesetzt wird, hängt von passenden Referenzannotationen ab. Lokale Befunde können helfen, sind aber keine vorab verpflichtende Architektur. |
| O3 | **Definition der Evidenz** (Länge, ob vorab gefiltert, gleicher Informationsstand wie bei den Annotatoren) | AttributionBench zeigt, dass Informationsunterschiede zwischen Modell und Annotation einen Teil der Fehler erklären. Das beeinflusst die Interpretation aller Signale. |
| O4 | **Rechenbudget und Hardware** | Bestimmt später die praktische Auswahl und technische Tests. Bis dahin werden dokumentierte Anforderungen erfasst. Eine offene Ressourcenfrage verhindert die Aufnahme in den vorläufigen Literaturpool nicht. |
| O5 | **Zulässigkeit proprietärer APIs und externer Suche** | Entscheidet über P5 für Verfahren wie SAFE oder die originale FActScore-Pipeline. Auch die Reproduzierbarkeit (V10) hängt daran. |
| O6 | **Generatorzugriff und Mehrfach-Sampling** | Entscheidet über Sampling-basierte Signale (z. B. SelfCheckGPT). Hängt davon ab, ob die Antworten selbst erzeugt oder aus bestehenden Datensätzen übernommen werden. |
| O7 | **Nachweis des Peer Reviews im konkreten Venue bzw. Track** | Hauptprogramm, Findings, Workshops und Industry-Tracks sind zulässig, sofern die konkrete Veröffentlichung nachweislich begutachtet wurde. Ein Venue-Label oder DBLP-Eintrag allein genügt nicht als Nachweis. |
| O8 | **Konsequenzen konkreter Nutzungs- oder Datenrisiken** | Nutzungsbedingungen werden gegen das tatsächliche Vorhaben geprüft. Datenüberschneidungen werden nach Judge-Training, Entwicklung und abschließendem Test getrennt bewertet. Verbindliche Konsequenzen werden als begründete Protokolländerung festgehalten. |
| O9 | **Gleiche Modellbasis für Judge und einen Verifier?** | Modellidentität und mögliche gemeinsame Fehler werden dokumentiert. Ob daraus ein relevanter Bias entsteht, ist im eigenen Aufbau zu prüfen; Befunde aus allgemeinen paarweisen Präferenzvergleichen werden nicht ungeprüft auf diese Aufgabe übertragen. |

---

## 9. Erste Suchstrategie für die Kandidatenrecherche (Arbeitsschritt E)

### 9.1 Offene Suchfragen (ohne vorab festgelegte Familien)
- SQ1: Welche Verfahren prüfen, ob ein generierter Text durch einen gegebenen Quelltext gestützt wird, auf beliebiger Granularität?
- SQ2: Welche Verfahren prüfen einzelne Inhaltsaspekte (z. B. Zahlen, Zeitangaben, Entitäten, Relationen, Negation) zwischen Text und Quelle?
- SQ3: Welche Verfahren lokalisieren nicht gestützte Stellen (Span-, Token- oder Satzebene) in langen Antworten?
- SQ4: Wie werden lokale Prüfergebnisse zu Antwort- oder Dokumenturteilen aggregiert?
- SQ5: Welche Arbeiten berichten Fehleranalysen, Robustheit, Kalibrierung oder Domänentransfer solcher Prüfer?
- SQ6: Welche Arbeiten kombinieren mehrere Prüfsignale oder lernen, ihnen zu vertrauen (Fusion, Gating, Learning-to-defer, signalbedingte Judges)? Das ist wichtig für die Einordnung der eigenen Arbeit, nicht primär für die Kandidatenauswahl.

### 9.2 Englische Suchbegriffe (in Blöcken kombinierbar)
- **Block A – Aufgabe:** "factual consistency", "faithfulness", "groundedness", "grounded factuality", "attribution evaluation", "evidence-based verification", "hallucination detection", "unsupported claim detection", "source-grounded", "context-faithful", "citation verification", "entailment-based evaluation"
- **Block B – Setting:** "retrieval-augmented generation", "RAG", "long-form", "summarization", "question answering", "document-grounded dialogue"
- **Block C – Granularität und Ausgabe:** "sentence-level", "claim-level", "atomic facts", "span-level", "token-level", "fine-grained", "aggregation", "decomposition"
- **Block D – Teilaspekte (nur als Beispiele, offen erweiterbar):** "numerical consistency", "temporal consistency", "entity consistency", "named entity overlap", "semantic similarity", "relation consistency", "negation"
- **Block E – Eigenschaften und Ressourcen:** "calibration", "threshold", "robustness", "adversarial", "out-of-domain", "error analysis", "data contamination", "benchmark", "meta-evaluation"

Beispielstrings: `("factual consistency" OR groundedness OR "attribution evaluation") AND (detector OR metric OR verifier)`; `("hallucination detection" AND "retrieval-augmented") AND (span OR token)`. Plattformen ohne Boolesche Operatoren werden mit kurzen Kombinationen aus Block A und einem weiteren Block abgefragt.

### 9.3 Plattformen und Zeitraum
- **Primär:** ACL Anthology (Volltextsuche), Semantic Scholar, DBLP (Venue-Prüfung), OpenReview (ICLR, NeurIPS, COLM-Entscheidungen), Google Scholar (Vorwärtssuche), arXiv (nur zum Auffinden, danach P2-Prüfung).
- **Für Implementierungen:** Links in den Papern, GitHub, Hugging Face (nur zum Auffinden und zur Lizenzprüfung, nicht als wissenschaftlicher Beleg).
- **Zeitraum:** Für die erste breite Suche wird keine pauschale Untergrenze festgelegt. Falls der Suchumfang begrenzt werden muss, werden Zeitpunkt, Begründung und Folgen dokumentiert. Ältere Grundlagen und frühere Signalmethoden bleiben über Zitationsverfolgung zugänglich.

### 9.4 Snowballing (nach Wohlin)
- **Startset:** Übersichts- und Benchmarkarbeiten aus Abschnitt 3 (TRUE, SummaC, LLM-AggreFact/MiniCheck, AttributionBench, RAGTruth, Ji et al.), ergänzt um aktuelle Surveys, die in der Datenbanksuche gefunden werden.
- **Rückwärts:** Referenzlisten der Startarbeiten. **Vorwärts:** Zitationen über Semantic Scholar bzw. Google Scholar.
- **Iteration:** bis eine Runde keine neuen Verfahrens-IDs mehr liefert, die P1 erfüllen, oder bis ein vorab festgelegtes Zeitbudget erreicht ist. Das Abbruchkriterium wird dokumentiert. Jede Suche wird im Suchlog mit Datum, Plattform, Suchstring, Filtern, Trefferzahl und Zahl neuer Treffer nach Deduplizierung festgehalten.

### 9.5 Dokumentation von Protokolländerungen
[M] Jede Änderung nach Version 1.0 wird in einem Änderungsprotokoll erfasst (in Anlehnung an die Forderung nach einem vorab festgelegten, nachvollziehbaren Protokoll bei Kitchenham/Charters und an die Transparenzforderung für Abkürzungen bei Cochrane Rapid Reviews):

| Version | Datum | Betroffener Abschnitt/Kriterium | Änderung | Begründung | Auslöser | Auswirkung auf bereits geprüfte Kandidaten |
|---|---|---|---|---|---|---|
| 1.0 | 28.11.2026 | Gesamtprotokoll | Arbeitsfassung festgehalten; P1, Statusregeln, Verfahrenszuordnung, Kalibrierung, Datenüberschneidungen und gestufte technische Prüfung präzisiert. | Widerspruchsfreie Auswahlregeln und praktikabler Beginn der Kandidatensuche. | Besprechung der vom Nutzer gelieferten Ausgangsfassung. | In diesem Dokument wurde noch keine Kandidatenprüfung oder Auswahl dokumentiert. |

Regeln: Eine Änderung wird nie stillschweigend rückwirkend angewendet. Bereits geprüfte Kandidaten werden gegen das geänderte Kriterium neu geprüft, und die Neubewertung wird vermerkt. Das Protokoll wird versioniert abgelegt, etwa in einem Git-Repository mit Tags.

---

## 10. Grenzen und noch ausstehende Quellenprüfung

- Die strukturierte eigene Kandidatensuche beginnt nach Festhalten dieser Arbeitsfassung. Die im KI-Ausgangsbericht behaupteten Suchhandlungen werden nicht als unabhängig bestätigte eigene Recherche ausgegeben.
- Die orientierende Literaturübersicht ist keine Vorauswahl. Ihre Angaben, insbesondere Leistungszahlen und aktuelle Implementierungsabhängigkeiten, sind vor der Übernahme in die Masterarbeit gezielt an Originalquellen zu prüfen.
- Neu gesetzte Links zu Originalquellen ersetzen keine dokumentierte inhaltliche Prüfung. Quellenverfügbarkeit und konkrete Fundstellen werden bei der Kandidatenrecherche festgehalten.
- Literaturbefunde zu Komplementarität, Robustheit und Kalibrierung gelten für die jeweils untersuchten Bedingungen. Ihre Übertragbarkeit bleibt zu untersuchen.
- Das Dokument beansprucht keine vollständige Literaturabdeckung und keine vollständige Umsetzung von PRISMA, Scoping- oder Rapid-Review-Leitlinien.
- Das Auswahlprotokoll ist eine Arbeitsfassung. Offene Fragen in Abschnitt 8 werden im Projektverlauf entschieden, dokumentiert und konsistent auf betroffene Kandidaten angewendet.
- Die Originaldatei im Downloads-Ordner bleibt als Herkunftsnachweis erhalten. Die Korrekturen dieser Fassung enthalten keine neue umfassende Literaturrecherche und keine technische Ausführung der genannten Verifier.

---

## Quellen

1. [The PRISMA 2020 statement: an updated guideline for reporting systematic reviews - PubMed](https://pubmed.ncbi.nlm.nih.gov/33782057/)
2. [The PRISMA 2020 statement: an updated guideline for reporting systematic reviews](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8008539/)
3. [Cochrane rapid reviews methods group offers evidence-informed guidance to conduct rapid reviews](https://www.rti.org/publication/cochrane-rapid-reviews-methods-group-offers-evidence-informed-guidance-conduct-rapid-reviews)
4. [Cochrane Rapid Reviews Methods Group offers evidence-informed guidance to conduct rapid reviews - Journal of Clinical Epidemiology](<https://linkinghub.elsevier.com/retrieve/pii/S0895-4356(20)31146-X>)
5. [Updated recommendations for the Cochrane rapid review methods guidance for rapid reviews of effectiveness](https://www.bmj.com/content/384/bmj-2023-076335)
6. [PRISMA Extension for Scoping Reviews (PRISMA-ScR): Checklist and Explanation](https://www.acpjournals.org/doi/10.7326/M18-0850)
7. [PRISMA Extension for Scoping Reviews (PRISMA-ScR): Checklist and Explanation](https://cfrps.unistra.fr/fileadmin/uploads/websites/cfrps/Recherche/ressources_utles_pour_recherche/PRISMA-ScR.pdf)
8. [PRISMA Extension for Scoping Reviews (PRISMA-ScR): Checklist and Explanation - PubMed](https://pubmed.ncbi.nlm.nih.gov/30178033/)
9. [(PDF) Guidelines for performing Systematic Literature Reviews in Software Engineering](https://www.researchgate.net/publication/302924724_Guidelines_for_performing_Systematic_Literature_Reviews_in_Software_Engineering)
10. [Systematic Literature Reviews](https://link.springer.com/content/pdf/10.1007/978-3-642-29044-2_4.pdf)
11. [\[PDF\] Guidelines for snowballing in systematic literature studies and a replication in software engineering](https://www.semanticscholar.org/paper/Guidelines-for-snowballing-in-systematic-literature-Wohlin/0961e2650b3a62a1d198a046bef5f0700ab8c08f)
12. [Guidelines for snowballing in systematic literature studies and a replication in software engineering](https://ouci.dntb.gov.ua/en/works/4rzKNPY4/)
13. [Proceedings of the 2024 Conference on Empirical Methods in Natural Language](https://aclanthology.org/2024.emnlp-main.499.pdf)
14. [Measuring Attribution in Natural Language Generation Models](https://openalex.org/works/W4381432831)
15. [Measuring Attribution in Natural Language Generation Models](https://scite.ai/reports/10.48550/arxiv.2112.12870)
16. [Measuring Attribution in Natural Language Generation Models](https://direct.mit.edu/coli/article/49/4/777/116438/Measuring-Attribution-in-Natural-Language)
17. [A Leaderboard for Grounded Factuality](https://llm-aggrefact.github.io/blog)
18. [GitHub - Liyan06/MiniCheck: MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents \[EMNLP 2024\] · GitHub](https://github.com/Liyan06/MiniCheck)
19. [lytang/LLM-AggreFact · Datasets at Hugging Face](https://huggingface.co/datasets/lytang/LLM-AggreFact)
20. [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00453/109470/SummaC-Re-Visiting-NLI-based-Models-for)
21. [SummaC: Re-Visiting NLI-based Models for Inconsistency Detection in Summarization](https://transacl.org/index.php/tacl/article/view/3397)
22. [VERITAS-NLI : Validation and Extraction of Reliable Information Through Automated Scraping and Natural Language Inference](https://arxiv.org/pdf/2410.09455)
23. [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function](https://aclanthology.org/2023.acl-long.634/)
24. [GitHub - yuh-zha/AlignScore: ACL2023 - AlignScore, a metric for factual consistency evaluation. · GitHub](https://github.com/yuh-zha/AlignScore)
25. [ALIGNSCORE: Evaluating Factual Consistency with A Unified Alignment Function](https://arxiv.org/pdf/2305.16739)
26. [\[2305.14251\] FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation](https://arxiv.org/abs/2305.14251)
27. [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents](https://aclanthology.org/2024.emnlp-main.499.pdf)
28. [Proceedings of the 62nd Annual Meeting of the Association for Computational](https://aclanthology.org/2024.acl-long.585.pdf)
29. [QAFactEval: Improved QA-Based Factual Consistency ...](https://aclanthology.org/2022.naacl-main.187.pdf)
30. [\[1910.12840\] Evaluating the Factual Consistency of Abstractive Text Summarization](https://arxiv.org/abs/1910.12840)
31. [\[PDF\] Entity-level Factual Consistency of Abstractive Text Summarization](https://www.semanticscholar.org/paper/Entity-level-Factual-Consistency-of-Abstractive-Nan-Nallapati/06f6869f8eb90a35148f1dde9a4baff03460d699)
32. [Entity-level Factual Consistency of Abstractive Text Summarization Feng Nan1](https://cdn.amazon.science/a8/6d/29d600314f05a9f8f1504f2ca80a/entity-level-factual-consistency-of-abstractive-text-summarization.pdf)
33. [Long-form factuality in large language models Jerry Wei∗1](https://arxiv.org/pdf/2403.18802)
34. [NeurIPS Poster Long-form factuality in large language models](https://neurips.cc/virtual/2024/poster/96675)
35. [SELFCHECKGPT: Zero-Resource Black-Box Hallucination ...](https://aclanthology.org/2023.emnlp-main.557.pdf)
36. [FActScore/factscore/factscorer.py at main · shmsw25/FActScore · GitHub](https://github.com/shmsw25/FActScore/blob/main/factscore/factscorer.py)
37. [FActScore – offizielles Repository und Anwendungshinweise](https://github.com/shmsw25/FActScore)
38. [Any way to run without an OpenAI key? · Issue #34 · shmsw25/FActScore · GitHub](https://github.com/shmsw25/FActScore/issues/34)
39. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
40. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
41. [On calibration of modern neural networks](https://dl.acm.org/doi/10.5555/3305381.3305518)
42. [\[1706.04599\] On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)
43. [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents Liyan Tang♢ |](https://arxiv.org/pdf/2404.10774)
44. [GitHub - hitz-zentroa/lm-contamination: The LM Contamination Index is a manually created database of contamination evidences for LMs. · GitHub](https://github.com/hitz-zentroa/lm-contamination)
45. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/file/a85b405ed65c6477a4fe8302b5e06ce7-Paper-Conference.pdf)
46. [Measuring Attribution in Natural Language Generation Models - ACL Anthology](https://aclanthology.org/2023.cl-4.2/)
47. [TRUE: Re-evaluating Factual Consistency Evaluation - Tel Aviv University](https://cris.tau.ac.il/en/publications/true-re-evaluating-factual-consistency-evaluation)
48. [TRUE: Re-evaluating Factual Consistency Evaluation - ACL Anthology](https://aclanthology.org/2022.naacl-main.287/)
49. [SummaC: Re-Visiting NLI-based Models for - ProQuest](https://www.proquest.com/docview/2893941543)
50. [Evaluating the Factual Consistency of Abstractive Text Summarization - ACL Anthology](https://aclanthology.org/2020.emnlp-main.750/)
51. [Entity-level Factual Consistency of Abstractive Text Summarization - ACL Anthology](https://aclanthology.org/2021.eacl-main.235/)
52. [QAFactEval: Improved QA-Based Factual Consistency Evaluation for Summarization - ACL Anthology](https://aclanthology.org/2022.naacl-main.187/)
53. [AlignScore: Evaluating Factual Consistency with A Unified Alignment Function - ACL Anthology](https://aclanthology.org/2023.acl-long.634/)
54. [FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation - ACL Anthology](https://aclanthology.org/2023.emnlp-main.741/)
55. [SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models - ACL Anthology](https://aclanthology.org/2023.emnlp-main.557/)
56. [MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents - ACL Anthology](https://aclanthology.org/2024.emnlp-main.499/)
57. [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models - ACL Anthology](https://aclanthology.org/2024.acl-long.585/)
58. [dblp: RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.](https://dblp.org/rec/conf/acl/NiuWZXSZS024.html)
59. [AttributionBench: How Hard is Automatic Attribution Evaluation? - ACL Anthology](https://aclanthology.org/2024.findings-acl.886/)
60. [Long-form factuality in large language models](https://dl.acm.org/doi/10.5555/3737916.3740483)
61. [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena Lianmin Zheng1∗](https://proceedings.neurips.cc/paper_files/paper/2023/file/91f18a1287b398d378ef22505bf41832-Paper-Datasets_and_Benchmarks.pdf)
62. [NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark - ACL Anthology](https://aclanthology.org/2023.findings-emnlp.722/)
63. [Survey of Hallucination in Natural Language Generation](https://cir.nii.ac.jp/crid/1360579820494762752)
64. [On Calibration of Modern Neural Networks Chuan Guo \* 1 Geoff Pleiss \* 1 Yu Sun](https://proceedings.mlr.press/v70/guo17a/guo17a.pdf)
65. [MiniCheck – offizielle Code-Lizenz](https://github.com/Liyan06/MiniCheck/blob/main/LICENSE)
66. [bespokelabs/Bespoke-MiniCheck-7B · Hugging Face](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B)
67. [NLP Evaluation in trouble: On the Need to Measure LLM Data Contamination for each Benchmark](https://www.alphaxiv.org/abs/2310.18018)
