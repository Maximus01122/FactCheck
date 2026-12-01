# FactCheck: VitaminC-Pilot

Der VitaminC-Pilot vergleicht **Qwen/Qwen3.5-4B allein** mit **demselben Judge und vorab berechneten Verifier-Signalen**. Eingabe ist jeweils genau ein Claim und sein Source-Text. Die Referenz ist das unveränderte VitaminC-Label: `SUPPORTS`, `REFUTES` oder `NOT ENOUGH INFO`.

**Prüfstand 30.11.2026:** J0 `1092024` ist erfolgreich abgeschlossen (COMPLETED, 0:0, 57:15 Minuten, 1.000/1.000 gespeicherte Antworten). Accuracy einschließlich Formatfehlern: **0,772**; Macro-F1: **0,740617**; Balanced Accuracy: **0,729101**; gültiges JSON einschließlich Schema: **998/1.000**. Die zwei Fehler sind ungültige Steuerzeichen in JSON-Zeichenketten bei 70 beziehungsweise 92 Ausgabetokens, keine Tokenlimit-Abbrüche. Alle Originalantworten bleiben erhalten. Eine lokale Ergebniskopie liegt unter `artifacts/pilot_launch/20261129T223512Z/J0_completed/`.

Historischer Stand vor der CPU-Fortsetzung: Entities war mit 1.000/1.000 Fällen abgeschlossen. Bei QAFactEval erwiesen sich die ursprünglich angesetzten **8 GiB pro Aufgabe als unzureichend**: Sechs Teile endeten mit OUT_OF_MEMORY; die beiden übrigen wurden zur kontrollierten Wiederaufnahme beendet. 40 bereits gespeicherte QA-Signale wurden konsistent gesichert, die ursprünglichen Cache-Dateien bleiben erhalten. Nach einem zusätzlichen, vor dem Modellstart behobenen Einreichungsverzeichnis-Fehler (`1092047`) laufen seit 30.11.2026 etwa 00:55 Uhr alle acht QA-Teile unter **Array `1092055` mit je 24 GiB und zwei CPUs**. Die unveränderten CPU-Startdateien werden weiterverwendet; es wurden nur Scheduler-Ressourcen und Abhängigkeiten angepasst. Cache-Einträge werden bei identischer Produzentenidentität wiederverwendet; andere Hardware-/Umgebungsidentitäten können eine Neuberechnung auslösen. Der vollständige J0-Run und das Entity-Ergebnis blieben per SHA-256-Vergleich unverändert. Beleg: `qa_memory_retry_20261129T235552863914Z.json` im Einreichungsordner.

**Aktueller Stand 30.11.2026, 11:23 Uhr (Europe/Berlin):** Alle sechs Verifier/Signale sind für sämtliche 1.000 Eingaben fertig berechnet. RefChecker übernimmt 697 unveränderte CPU-Ergebnisse und ergänzt 303 Ergebnisse auf einer tatsächlich getesteten RTX A6000. JE läuft als Teil von **Job `1092127` auf worker-5**; 82 Antworten waren zum Prüfzeitpunkt gespeichert. J0 bleibt unverändert. Die alten CPU-RefChecker-Aufträge und der noch wartende CPU-JE wurden erst nach vollständiger Featurevalidierung beendet. Der Gesamtpilot ist noch nicht abgeschlossen. Die folgenden Abschnitte dokumentieren historische Ressourcenentscheidungen und frühere Job-IDs.

## Speichertest der GPU-Verifier vor einer Ressourcenänderung

Stand 30.11.2026, etwa 01:17 Uhr (Europe/Berlin): `1092025` wartet mit `Priority`, ohne offene Abhängigkeit. Auf beiden A6000-Knoten sind alle acht GPUs zugeteilt; zusätzlich sind nur rund 0,8 beziehungsweise 14,6 GiB RAM noch zuteilbar. Weniger Host-RAM allein garantiert daher keinen früheren Start. Die bestehende Anforderung bleibt zunächst **24 GiB**.

Der separate Zehner-Test `1092066` auf der freien Quadro RTX 8000 (`worker-2`) scheiterte vor dem Modellladen: Treiber 550.127.05 ist mit der unveränderten CUDA-/PyTorch-Hauptumgebung nicht kompatibel. Das ist **keine gültige RAM-Messung**; daraus wurde keine Reduktion abgeleitet. Treiber und Umgebungen wurden nicht verändert.

**Speichertest `1092067`** ist mit **10 GiB Host-RAM, vier CPUs, einer A6000 und 15 Minuten Laufzeit** eingereiht. Er führt MiniCheck, AlignScore, RefChecker und Similarity nacheinander auf den zehn vorhandenen echten Entwicklungsbeispielen aus. Entities ist bereits vollständig berechnet und wird nicht erneut ausgeführt; QAFactEval läuft separat auf CPU. Der Test verwendet die unveränderte Pilotkonfiguration, Modellrevisionen und BF16-Auswahl der Hauptumgebung, einen eigenen Cache und erfasst Prozess-RSS sowie Job-/Step-Cgroup-Spitzen einschließlich Kindprozessen. Der Test verändert keine Pilot-Signale oder J0-Ergebnisse.

Die nachgelagerte CPU-Prüfung **`1092068`** hängt ausschließlich mit `afterany:1092067` am Test. Sie senkt **nur den noch wartenden Job `1092025` auf 14 GiB**, wenn alle vier Komponenten je zehn gültige Signale liefern, Slurm den Test mit COMPLETED/0:0 bestätigt, A6000/BF16 und das 10-GiB-Limit nachgewiesen sind und eine zum Testjob gehörende Cgroup-Speicherspitze unter dem Limit erfasst wurde. GPU, CPUs und Startkommando des Produktionsjobs müssen weiterhin unverändert sein. Andernfalls bleibt die Anforderung unverändert; ein bereits gestarteter Produktionsjob wird nicht angefasst. 14 GiB enthalten 4 GiB Reserve gegenüber dem getesteten Limit. Ein Zehner-Test garantiert den Speicherbedarf aller 1.000 Beispiele nicht.

Prüfskripte als separat versionierte Ablaufsteuerung: `operations/gpu_verifier_memory_probe.sh`, `operations/assess_gpu_verifier_memory.py` und `operations/cluster_assess_gpu_memory.sh`. Ihre eingereichten Kopien liegen unter `/nfs/data8/fuchs/factcheck-*.{sh,py}`. Testprotokolle liegen unter `artifacts/cluster/gpu-verifier-memory-JOBID.{log,json}`; der Entscheidungsbeleg einschließlich Prüfkriterien, Skript-/Berichtshashes und Vorher-/Nachher-Ressourcen unter `artifacts/pilot_launch/20261129T223512Z/gpu_memory_assessment_JOBID.json`. Zum obigen Prüfzeitpunkt wartet der A6000-Test noch; eine erfolgreiche Messung oder erfolgte RAM-Reduktion wird damit nicht behauptet.

### Prüfung aller GPU-Typen und Öffnung des Speichertests

Aktualisierung 30.11.2026, etwa 01:36 Uhr (Europe/Berlin). Der vollständige Slurm-Bestand umfasst **55 GPUs auf major** und **12 auf minor**. Eine freie Scheduler-Zuteilung belegt noch keine funktionierende CUDA-Ausführung. Die folgenden Werte sind eine Momentaufnahme; Beleg: `artifacts/cluster/gpu_inventory_20261130.json`.

| Partition | GPU-Typ | Bestand | Nicht zugeteilt | Befund |
|---|---|---:|---:|---|
| major | Quadro RTX 8000 | 15 | 1 | Freier Platz auf worker-2: Hauptumgebung im Test 1092066 wegen zu altem Treiber nicht ausführbar. |
| major | RTX 3090 | 8 | 0 | Als weiterer Kandidat für den vollständigen Speichertest freigegeben; noch kein Funktionstest auf diesem Knoten. |
| major | A100 | 4 | 0 | Als Testkandidat freigegeben; noch kein Funktionstest. |
| major | RTX A6000 | 16 | 0 | Vorhandene reale Modelltests bestanden; derzeit belegt. |
| major | A40 | 4 | 0 | Als Testkandidat freigegeben; noch kein Funktionstest. |
| major | RTX 4090 | 2 | 1 | Erneuter Test 1092069: nvidia-smi erfolgreich, CUDA-Initialisierung in der Hauptumgebung fehlgeschlagen. |
| major | L40S | 4 | 0 | Als Testkandidat freigegeben; noch kein Funktionstest. |
| major | Blackwell | 2 | 2 | Knoten worker-10 DOWN/NOT_RESPONDING; keine nutzbaren freien Plätze. |
| minor | GTX 1080 Ti | 4 | 0 | Alle zugeteilt. |
| minor | RTX 2080 | 2 | 0 | Alle zugeteilt. |
| minor | RTX 2080 Ti | 6 | 0 | Alle zugeteilt. |

Am 30.11.2026 um etwa 01:36 Uhr wurde **ausschließlich der wartende Test 1092067** von einer festen A6000-Anforderung auf eine generische GPU mit Ausschluss von worker-1, worker-2, worker-8 und worker-10 umgestellt. Damit sind **36 GPUs auf sechs Knoten** mögliche Testplätze: worker-3 bis worker-7 sowie worker-9. 10 GiB RAM, vier CPUs, 15 Minuten und zehn echte Entwicklungsfälle bleiben gleich. Das öffnet zusätzliche Startmöglichkeiten, garantiert jedoch keinen früheren Start. Die erste erneut abgefragte Startprognose blieb bei 30.11.2026, 23:14:28 Uhr; sie ist unverbindlich.

Die ursprüngliche automatische Bewertungsregel wurde für diese neue Auswahl präzisiert: **1092068 darf 1092025 erst nach vollständig bestandenem Test und den bereits genannten Speichermessungen auf 14 GiB RAM und genau den erfolgreich getesteten GPU-Typ/Knoten umstellen.** Die Zuordnung von GPU-Name und einem der sechs freigegebenen Knoten wird zusätzlich geprüft. Bei einem anderen oder unbekannten Gerät, geänderter Präzision, OOM, fehlender Messung oder bereits laufender Produktion erfolgt keine Änderung. Modelle, festgelegte Revisionen, Prompts, Daten, Bibliotheken und der eingefrorene Experimentcode bleiben unverändert. Die Hardware des Signalproduzenten wird gespeichert; die eingefrorene Konfiguration erlaubt bereits die Übertragung fertiger Features zwischen unterschiedlicher Hardware. JE bleibt auf seiner bisherigen A6000-Anforderung.

Vorher-/Nachher-Beleg: `artifacts/pilot_launch/20261129T223512Z/gpu_alternative_nodes_20261130.json`. Das frühere Bewertungsskript ist im Cluster-Artefaktordner gesichert, der neue Skripthash im Beleg erfasst. Die Freigabelogik wurde ohne Slurm-Mutationen mit einem zulässigen A100-Testbericht sowie mit OOM, fehlendem Bericht, laufender Produktion, unbekanntem Knoten und unpassendem Gerätenamen geprüft. Die weitere Diagnose `1092070` bestätigt den CUDA-Initialisierungsfehler sowohl in der Hauptumgebung (Torch 2.15.0+cu132) als auch in der bestehenden AlignScore-Umgebung (Torch 2.2.2+cu121). Ihre Slurm-Meldung COMPLETED/0:0 bedeutet erfolgreiche Sammlung des Diagnoseberichts, **nicht** erfolgreiche GPU-Ausführung. Die Ursache der Gerätezuordnung wurde damit nicht abschließend geklärt; es wurden keine fremden GPUs ausgewählt, Treiber geändert oder Pakete installiert. `worker-8` bleibt ausgeschlossen. Belege: `artifacts/cluster/gpu-health-1092069.{json,log}` und `gpu-diagnose-1092070.{json,log}`.

Zusätzliche Betriebsskripte: `operations/gpu_health.sh` und `operations/diagnose_4090.sh`. Das sind Ablauf-/Kompatibilitätsprüfungen, keine zusätzlichen Pilotmessungen.

### Zeitgesteuerter CPU-Ersatz bis 03:00 Uhr

Am 30.11.2026 wurde ausdrücklich beauftragt, spätestens bis 03:00 Uhr GPU- oder ersatzweise CPU-Berechnungen zu starten. Fremde Jobs dürfen nicht beendet werden. Die technische Scheduler-Freigabe ist kein Beleg eines garantierten Startzeitpunkts; ausreichende Vorlaufzeit und eine zweite Prüfung sind vorgesehen.

Der CPU-Funktionstest **1092071** prüft Qwen und alle vier bislang für GPU vorgesehenen Komponenten auf echten vorhandenen Entwicklungsfällen, in einer eigenen 48-GiB-/8-CPU-Zuteilung auf `minor`, ohne GPU. `operations/cpu_fallback.yaml` ändert ausschließlich Ausführungsgeräte auf CPU und setzt für Qwen, MiniCheck, RefChecker und Similarity **BF16 explizit**, entsprechend ihrer bisherigen effektiven A6000-Präzision. AlignScore bleibt in seiner bestehenden FP32-Umgebung. Gewichte, Revisionen, Prompts, Seeds, Datenauswahl und Ausgabegrenzen bleiben gleich. Die separate Partition `CPU` ist für die dem Account zugewiesenen QoS nicht freigegeben und wird nicht verwendet.

**CPU-Test abgeschlossen:** 1092071 endete mit COMPLETED/0:0 nach **12:14 Minuten**. Qwen erzeugte eine Antwort mit 78 Ausgabetokens; MiniCheck, AlignScore, RefChecker und Similarity verarbeiteten jeweils zwei echte Entwicklungsfälle erfolgreich. Die vollständige Slurm-Speichermessung beträgt rund **32,77 GiB MaxRSS**, der separat gemeldete Prozess-Höchstwert rund 17,09 GiB; die Werte messen unterschiedliche Bereiche und werden nicht gleichgesetzt. Die Produktionsanforderung für RefChecker bleibt konservativ bei 48 GiB. Originalberichte: `artifacts/cluster/cpu-fallback-probe-1092071.json` und `cpu_fallback_validation.json`. Dies ist ein Funktionstest, kein gestarteter 1.000er-CPU-Produktionslauf.

**1092073** ist direkt bei Slurm für **02:25 Uhr Europe/Berlin** eingereicht, **1092074** für **02:40 Uhr** als Wiederholungsprüfung; beide auf `minor`, je eine CPU und 2 GiB RAM, ohne GPU, mit `afterany:1092071`. Damit benötigt die Umschaltentscheidung keine laufende SSH-Verbindung und keinen wachen Laptop. Beide prüfen den vollständig bestandenen CPU-Modelltest, bevor sie Produktionsjobs einreichen. Ein Modelltestfehler bleibt ein sichtbarer Fehler; er wird nicht als Bereitschaft behandelt.

`operations/deadline_cpu_switch.py` prüft vor einer Stornierung **Benutzer-ID 33284, exakten Jobnamen und das erwartete Startkommando** der vier selbst eingereichten Aufträge 1092025, 1092027, 1092067 und 1092068. Die Stornierung erfolgt zusätzlich mit Slurms `--state=PENDING`-Filter. Ein inzwischen gestarteter GPU-Produktionsjob wird weiter ausgeführt. Läuft um 02:25 bereits der GPU-Speichertest, darf er bis zur zweiten Prüfung um 02:40 fertig werden. Andere Job-IDs, alle QA-Aufgaben sowie sämtliche fremden Jobs werden nicht beendet.

| Situation zum Umschaltzeitpunkt | Fortsetzung |
|---|---|
| JE läuft bereits auf GPU oder ist abgeschlossen | GPU-Kette bleibt erhalten; kein doppelter CPU-Lauf. |
| GPU-Verifier laufen bereits oder sind abgeschlossen, JE wartet | GPU-Verifier bleiben erhalten; JE wird auf CPU eingereiht und wartet auf GPU-Signale und noch offene QA-Ergebnisse. |
| GPU-Verifier warten weiterhin | Eigene noch wartende GPU-Stufen werden beendet; MiniCheck, AlignScore und Similarity werden als eigene CPU-Jobs eingereiht, RefChecker als zwei CPU-Teile zu je 500 Beispielen. JE folgt nach vollständigen Signalen. |

Die CPU-Produzenten nutzen zwei CPUs/10 GiB für MiniCheck und AlignScore, zwei CPUs/4 GiB für Similarity sowie je acht CPUs/48 GiB für die beiden RefChecker-Teile. JE erhält acht CPUs/32 GiB. Alle laufen regulär über Slurm auf `minor`, besitzen getrennte Caches und dürfen bis zu sieben Tage rechnen. Das sind Ressourcenanforderungen, keine Laufzeitprognose. Die Array-Aufgabe wird explizit als Shard-Index weitergegeben.

**Nachvollziehbare neue Fortsetzung statt Änderung des alten Manifests:** Die CPU-Ausführung erhält einen eigenen Lauf mit eigenem Profil-/Konfigurationsfingerabdruck und einer Kopie ihrer Ablaufskripte. Der abgeschlossene originale GPU-J0-Lauf wird mit Prüfsummen als Baseline referenziert, nicht neu berechnet und nicht umetikettiert. Daher ist J0 weiterhin ein GPU-Lauf, JE gegebenenfalls ein CPU-Lauf: gleiche effektive neuronale Präzision, aber andere Hardware/Kernels. Diese Abweichung wird in `baseline_inheritance.json` und nach Abschluss in `comparison.json` ausgewiesen; numerische Identität wird nicht behauptet.

Vorhandene QA-/Entity-Ergebnisse werden erst nach Prüfung von Originalpilot, Daten-/Receipt-Prüfsummen, exakten Beispiel-IDs, Eingabehashes und unveränderter Produzentenidentität in die neue Fortsetzung übernommen. Die Originaldateien bleiben unverändert; neue Transportbelege verweisen auf die Originalbelege, deren exakte Kopien separat aufbewahrt werden. Bei bereits laufenden GPU-Verifiern bleibt deren Spezifikation unverändert; nur der Judge wechselt über `operations/judge_only_cpu_fallback.yaml` auf CPU. Kein Modell wird während eines laufenden Verifier-Teils zwischen Geräten gewechselt.

Belege unter `artifacts/pilot_launch/20261129T223512Z/`: `cpu_deadline_activation.json`, `cpu_fallback_run.json`; der alte Pilot bekommt ausschließlich eine zusätzliche Verweisdatei `cpu_fallback_pointer.json`. Modelle und der eingefrorene Experimentquellcode bleiben unverändert. Die Schutz-/Übernahmeprüfung **1092072** hat reale Entity- und verfügbare QA-Receipts erfolgreich geprüft, methodische Fremdänderungen und falschen Benutzer/Jobnamen/Startbefehl abgelehnt, ohne echte Jobs zu beenden. Beleg: `artifacts/cluster/cpu_fallback_validation.json`.

### CPU-Fortsetzung tatsächlich gestartet am 30.11.2026

Die erste Umschaltung wurde zur Absicherung der Deadline auf **02:13 Uhr** vorgezogen. Dieser erste echte Versuch scheiterte sichtbar vor der Stornierung eines GPU-Auftrags: Auf dem Compute-Knoten war `/etc/slurm/slurm.conf` nicht lesbar. Die Modelltests und simulierten Ablaufprüfungen hatten diesen Scheduler-Clientzugang nicht bewiesen. Der fehlgeschlagene Versuch wurde nicht als erfolgreiche Übergabe gezählt.

Eine private Clientkonfiguration unter `.cache/slurm-client/slurm.conf` (Dateimodus **0600**, nicht in Git) übernimmt nur die für den Account sichtbaren Client-/Controller-/Accounting-Parameter. Authentifizierung bleibt `auth/munge`; Account, Partitionen, QoS und serverseitige Rechte bleiben unverändert. Einmalige Vorbereitung auf dem Login-Knoten, ohne Modellrechnung: `python3 operations/setup_slurm_client.py`. Das Umschaltskript exportiert diesen Pfad über `SLURM_CONF`. Der echte Compute-Test **1092084** konnte einen eigenen Job auslesen und den kleinen eigenen Folgejob **1092085** erfolgreich einreichen. Es wurde kein fremder Job verändert.

Danach wurde ausschließlich der fehlgeschlagene eigene Umschaltauftrag 1092073 erneut eingereiht und freigegeben. **Um 02:20 Uhr** wurde die CPU-Kette vollständig eingereicht. Die vier bekannten eigenen noch wartenden GPU-Aufträge 1092025, 1092027, 1092067 und 1092068 wurden nach Eigentümer-/Namens-/Kommandoprüfung mit Pending-Filter beendet. Die zweite Prüfung 1092074 um 02:40 bleibt idempotent: Eine bereits vollständig eingereichte CPU-Kette wird nicht doppelt gestartet.

| Komponente | Job | Tatsächliche Platzierung / Ressourcen | Bestätigter Start |
|---|---|---|---|
| MiniCheck | 1092086 | minor, worker-minor-1; 2 CPUs, 10 GiB, keine GPU | 02:20:32 |
| Similarity | 1092088 | minor, worker-minor-1; 2 CPUs, 4 GiB, keine GPU | 02:20:32; inzwischen 1.000/1.000 und COMPLETED/0:0 |
| AlignScore | 1092087 | minor, worker-minor-4; 2 CPUs, 24 GiB, keine GPU | 02:20:32; nach erhaltener Cache-Zwischensicherung zuletzt um 02:25:32 fortgesetzt |
| RefChecker, Teil 0/2 | 1092089_0 | minor, worker-minor-3; 8 CPUs, 48 GiB, keine GPU | 02:22:32 |
| RefChecker, Teil 1/2 | 1092089_1 | major, worker-8; 8 CPUs, 48 GiB, **keine GPU** | 02:25:32 |
| JE | 1092090 | minor; 8 CPUs, 32 GiB, keine GPU | Eingereiht; wartet auf vollständige Verifier- und QA-Ergebnisse |

Die ursprünglich von Slurm im Testmodus gelieferten CPU-Prognosen lagen nach 06:00 Uhr; tatsächliche Ausführung ist deshalb separat anhand von Startzeiten und gespeicherten Ergebnissen geprüft. AlignScore wurde zur Freigabe eines zusammenhängenden Achter-CPU-Platzes kurz umplatziert; 75 bereits gespeicherte Resultate waren vor der ersten Verschiebung konsistent gesichert. Seine konservative RAM-Anforderung wurde auf 24 GiB erhöht. Der noch wartende RefChecker-Teil 1 wurde schließlich auf den freien major-Knoten verschoben. Der laufende Teil 0 blieb bei Startzeit und Restarts unverändert. Beide Array-Teile besitzen weiter getrennte 500er-Aufträge und Caches; die bestehende JE-Abhängigkeit wartet auf das ganze Array.

Nur **ein** eigener Job läuft auf major; er nutzt ausschließlich CPU. Die defekte CUDA-Ausführung von worker-8 wird nicht verwendet. Die ursprünglichen QA-Jobs wurden nicht beendet; fertiggestellte Teile und der unveränderte GPU-J0-Lauf bleiben erhalten. Keine Installation, kein sudo, keine Arbeit auf der verbotenen Partition all und keine Modellrechnung auf dem Login-Knoten.

Der abschließende Startnachweis `overnight_start_audit_20261130.json` ist bestanden: alle fünf CPU-Produzenten vor 03:00 gestartet, echte Scores sämtlicher Komponenten gespeichert, Similarity vollständig, unveränderte 1.000 Beispiele, unveränderte Original-J0-/Pilot-/Entity-Prüfsummen, unveränderter eingefrorener Experimentcode und sämtliche bestehenden QA-Teile weiterhin erfolgreich oder laufend. JE ist korrekt für CPU abhängig von allen ausstehenden Signalen eingereiht. Der Nachweis bestätigt den **Produktionsstart**, nicht den Abschluss des gesamten Piloten.

Neuer CPU-Lauf: `runs/20261130T012009939320Z_vitaminc_1000_cluster_1024_cpu_fallback_pilot_a13f91e3`. Die eigene Konfiguration und die CPU-Methoden-/Ausgabegrenzen sind unverändert gegenüber dem bestandenen CPU-Test. Hardwareänderung gegenüber J0 ist explizit in `baseline_inheritance.json` protokolliert. Ein vollständiger Pilotabschluss wird noch nicht behauptet.

Belege: `cpu_deadline_activation.json`, `cpu_deadline_advanced_20261130.json`, `cpu_alignscore_resource_move_20261130.json` und `cpu_balanced_placement_20261130.json` im Einreichungsordner sowie `artifacts/cluster/slurm_client_validation.json`. Die historischen ursprünglichen Einreichungsressourcen bleiben in den früheren Belegen erhalten.

### GPU-Fortsetzung mit erhaltenen CPU-Ergebnissen

Am 30.11.2026 wurde nachträglich beauftragt, verbleibende RefChecker-Beispiele und JE auf einer geeigneten freien GPU auszuführen und sämtliche bisherigen Ergebnisse zu erhalten. Eine freie A6000 auf worker-5 hat zum Prüfzeitpunkt nur rund 7,7 GiB noch zuteilbaren Host-RAM. Ein echter GPU-/Speichertest unter 7 GiB ist deshalb Voraussetzung; die folgende Steuerung allein behauptet noch keinen erfolgreichen GPU-Wechsel.

Die bisherigen CPU-Caches werden per SQLite-Backup konsistent gesichert. Ihre vollständigen Produzentenidentitäten lassen sich aus dem vorhandenen CPU-Modelltest und der tatsächlichen Plattform rekonstruieren: Der SHA-256-Fingerabdruck muss exakt dem gespeicherten Cache entsprechen, und jeder ursprüngliche Cache-Schlüssel wird aus genau seinem Claim/Source/Satz-Eingang erneut berechnet. Nur vollständig zuordenbare, unveränderte Ergebnisse werden übernommen. Die CPU-Originaldateien werden nicht überschrieben oder als GPU-Ausgaben umetikettiert.

`operations/gpu_continuation.py` berechnet ausschließlich fehlende Beispiele mit denselben RefChecker-Checkpoints und BF16. Schon fertige CPU-Ergebnisse haben Vorrang, auch wenn ein GPU-Smoke-Test dieselben Fälle zu Vergleichszwecken prüft. Die Herkunft wird je Beispiel im Produzentenregister festgehalten. CPU- und GPU-Ergebnisse können numerisch oder bei generierten Tripeln abweichen; identische Ausgaben werden nicht vorausgesetzt. Präzision, Modellrevisionen, Methode, Eingaben, Ausgabegrenzen und Judge-Prompt bleiben fest.

Da die bisherige Feature-Schnittstelle pro Verifier eine einheitliche Ausführungsspezifikation verlangt, erhält der gemischte RefChecker einen ausdrücklich **nicht ausführbaren Replay-Deskriptor** `frozen_refchecker_outputs`. Dies ist kein neuer Faktenprüfer: Seine unveränderlichen Ausgaben stammen nachweislich aus den ursprünglichen CPU-/GPU-RefChecker-Produzenten. Jede Originalidentität, Beispielzuordnung und Signalprüfsumme bleibt im Register erhalten. Der unveränderte strenge Feature-Loader prüft den eingefrorenen Gesamtdatensatz; der Replay-Deskriptor darf nicht zur Neuberechnung von Scores verwendet werden.

Die GPU-Steuerung testet zunächst CUDA/BF16, RefChecker und Qwen mit echten Eingaben. Erst nach Erfolg wird der weitere eigene CPU-Produzent angehalten, abschließend gesichert und der Rest berechnet. Anschließend folgt JE **in derselben GPU-Zuteilung**, damit zwischen RefChecker und Judge kein zweiter freier GPU-Platz nötig wird. Alte CPU-Jobs werden erst nach vollständig validierter Ersatz-Featurekopie aus der Warteschlange genommen. Bei einem Fehler vor fertigen Ersatzfeatures werden ausschließlich die von dieser Migration angehaltenen eigenen CPU-Aufträge wieder freigegeben. Sämtliche Änderungen prüfen UID 33284, erwarteten Jobnamen und Startkommando. Ein zusätzlicher CPU-Nachlauf kann auch nach hartem GPU-Abbruch angehaltene CPU-Aufträge wiederherstellen.

Methoden-/Transportcode: `operations/gpu_continuation_data.py`; Tests: `operations/test_gpu_continuation_data.py` und `operations/gpu_continuation_validate.sh`. Sechs Tests prüfen unveränderte CPU-Payloads, Produzenten-/Eingabezuordnung, Abweisung von Überschreibungen und vollständige Abdeckung. Der gesonderte CPU-Metadatentest prüft die Replay-Schnittstelle gegen den ursprünglichen Feature-Loader, ohne Modellinferenz. Der tatsächliche GPU-Wechsel und die Produktionszahlen sind nachfolgend anhand der Laufbelege dokumentiert.

### Erfolgreicher GPU-Wechsel am 30.11.2026

Job **1092127**, major/major_student, erhielt eine **RTX A6000 auf worker-5**, vier CPUs und 7 GiB Host-RAM. CUDA/BF16, RefChecker auf zwei echten Eingaben und Qwen auf einem echten JE-Prompt wurden vor der Übernahme erfolgreich ausgeführt; Qwen lieferte gültiges JSON. Der Test meldete rund 14,31 GiB maximal belegten GPU-Tensorspeicher und 6,98 GiB historischen Prozess-RSS. Letzteres ist keine separat erfasste Cgroup-Obergrenze. Der vollständige RefChecker-Restlauf ist anschließend unter derselben Zuteilung erfolgreich abgeschlossen worden.

| Bestandteil | Tatsächlich verwendete Ergebnisse |
|---|---:|
| Bereits gespeicherte CPU-RefChecker-Ausgaben, vollständig unverändert | 697 |
| Auf GPU ergänzte RefChecker-Ausgaben | 303 |
| Vollständige Beispiele mit allen sechs Signalen | 1.000 |
| JE auf GPU, gespeicherte Antworten am 30.11. um 11:23 Uhr | 82 / 1.000 |

Der GPU-Diagnosecache enthält zusätzlich ein Vergleichsergebnis für einen bereits auf CPU bearbeiteten Fall. Dieses ersetzt **keine** CPU-Ausgabe und zählt nicht zu den 303 neuen Produktionsergebnissen. Entities und QAFactEval behalten regulär fehlende Scores bei: 52 Entity-Fälle ohne extrahierbare Entitäten und 24 QA-Fälle ohne verwendbare Fragen bleiben ausdrücklich `missing`, nicht künstlich 0.

Die Erhaltungsprüfung hat sämtliche 15 Prüfungen bestanden: exakte IDs und Eingabehashes, unveränderte Original-J0-Dateien, Original-CPU-RefChecker-Payloads, tatsächliche Produzenten aller 1.000 RefChecker-Ausgaben, sämtliche 5.000 Ausgaben der übrigen fünf Signale, Feature-/Registerprüfsummen und eingefrorener Experimentquellcode. Qwen verwendet weiterhin denselben Checkpoint, BF16, Prompt und maximal 1.024 neue Tokens. Die Hardwareherkunft wird je RefChecker-Beispiel dokumentiert; numerische CPU-/GPU-Gleichheit wird nicht behauptet.

Die bisherigen Cache-Dateien, konsistenten SQLite-Sicherungen und J0-Ergebnisse bleiben erhalten. Die beiden angehaltenen alten RefChecker-CPU-Aufträge und der noch wartende CPU-JE wurden erst nach erfolgreicher Prüfung der vollständigen Ersatzfeatures mit Eigentümer-/Namens-/Kommandoprüfung beendet. JE läuft danach in derselben GPU-Zuteilung weiter und speichert jede abgeschlossene Antwort transaktional. Ein Abbruch von JE erfordert keine erneute Verifier-Berechnung.

Belege auf dem Cluster unter `artifacts/pilot_launch/20261129T223512Z/gpu_resume_20261130/`: `gpu_smoke.json`, `final-cpu-snapshot.json`, `final-cpu-rows.jsonl`, `preservation_audit.json`, `state.json` und `GPU-1092127.log`. `gpu_continuation_run.json` im übergeordneten Einreichungsordner verweist auf die aktive Fortsetzung; der CPU-Lauf enthält zusätzlich `gpu_continuation_pointer.json`.

- GPU-Fortsetzung: `runs/20261130T100451085953Z_vitaminc_1000_gpu_continuation_gpu_continuation_fcc2463d` mit `producer_ledger.json`, `JE_config.json` und vollständiger Featurekopie.
- JE-Lauf: `runs/20261130T101739917084Z_vitaminc_1000_gpu_continuation_JE_frozen_mixed_producers_evaluate_0a7e95e9` mit laufend ergänzter `predictions.sqlite`.

## Ausführung des 1.000er-Piloten mit 1.024 Ausgabetokens

Für den angeforderten Pilotstart wird `configs/cluster_pilot_1024.yaml` verwendet. Auf ausdrückliche Nutzerentscheidung erhalten **J0 und JE jeweils 1.024 neue Ausgabetokens** statt des bisherigen Defaults von 384. Modellrevision, Prompt, Datenstichprobe, Labels und sechs Komponenten bleiben festgelegt. Die historischen Zehner-Prüfungen bleiben mit ihrem ursprünglichen Budget erhalten. Die größere Ausgabegrenze wird vor der Auswertung festgelegt, nicht anhand der 1.000 Labels optimiert.

Am 29.11.2026 um 23:35 Uhr (Europe/Berlin) wurde die Kette nach 87 bestandenen Cluster-Tests eingereicht: **J0 `1092024`, fünf GPU-/Hilfssignale `1092025`, QA-Array `1092026`, JE `1092027`**. Der erste bestätigte Status von J0 war PENDING (Priority), die Folgestufen warten auf ihre Abhängigkeiten. Einreichungsbeleg und laufbezogene Protokolle: `artifacts/pilot_launch/20261129T223512Z/`; dort wird `run.json` erstellt, sobald J0 seinen reproduzierbaren Lauf anlegt. Ein eingereichter Auftrag ist noch kein abgeschlossenes wissenschaftliches Ergebnis.

**Start bestätigt gegen 23:50 Uhr:** J0 läuft auf `worker-6` mit einer RTX A6000. Die ursprüngliche RAM-Anforderung von 24 GiB passte nicht in die noch zuteilbaren 6 beziehungsweise 10 GiB auf den A6000-Knoten. Ein aktueller Test des freien RTX-4090-Knotens (`1092028`) bestätigte dessen vorheriges Problem: `No devices were found`, Exitcode 6:0. Der separate Qwen-Speichertest `1092029` mit dem vorhandenen Italien-Entwicklungsfall erzeugte J0 und JE erfolgreich unter einer 8-GiB-Zuteilung (COMPLETED, 0:0). Daraufhin wurden ausschließlich die Slurm-RAM-Anforderungen der wartenden Judge-Jobs `1092024` und `1092027` auf **10 GiB** geändert. Die fünf Verifier behalten 24 GiB. Modell, Daten, Prompt und Generierungsparameter bleiben unverändert; Startskripte und Laufquellcode werden während dieses Piloten nicht verändert. Der Nachweis der tatsächlichen Scheduleranpassung liegt in `artifacts/pilot_launch/20261129T223512Z/resource_update_1092029.json`. Das ursprüngliche Einreichungsprotokoll bleibt erhalten.

Der Speichertest ist keine zusätzliche Pilotmessung. Seine JE-Antwort erreicht auch mit 1.024 Tokens die Ausgabegrenze; der Erfolg des Speichertests bestätigt daher die Ausführbarkeit, nicht vollständige JSON-Gültigkeit. Das gewählte Pilotbudget bleibt wie vom Nutzer festgelegt bei 1.024 und Formatfehler bleiben Teil der Auswertung.

Die Slurm-Regel `major_student` erlaubt einen laufenden Job und eine GPU gleichzeitig; `minor_student_prio` hat keine entsprechende Anzahlbegrenzung. Genutzt werden deshalb getrennte, voneinander abhängige Stufen:

| Stufe | Ressourcen | Abhängigkeit |
|---|---|---|
| J0: alle 1.000 Fälle ohne Signale | Eine A6000-GPU, `major` | Vorprüfungen erfolgreich; bereits laufend |
| Entities | Eine CPU-Aufgabe für alle 1.000 Fälle, `minor` | Unveränderliche Pilotdaten vorhanden; parallel zu J0 |
| QAFactEval | Acht CPU-Teile mit je 125 Fällen, `minor` | Unveränderliche Pilotdaten vorhanden; parallel zu J0 |
| MiniCheck, AlignScore, RefChecker und Similarity | Eine A6000-GPU, `major`; Modelle nacheinander; vorhandene Entities-Datei wird wiederverwendet | J0 und Entity-Aufgabe abgeschlossen |
| JE: alle 1.000 Fälle mit vollständigen Signalen; gepaarte Auswertung und Konfliktanalyse | Eine A6000-GPU, `major` | GPU-Stufe und gesamtes CPU-Array erfolgreich abgeschlossen |

**Umstellung am 30.11.2026 um 00:23 Uhr (Europe/Berlin):** Das noch wartende QA-Array `1092026` wurde durch **CPU-Array `1092032`** ersetzt. Dessen Aufgabe 0 berechnet Entities, Aufgaben 1–8 die acht QA-Shards; insgesamt höchstens vier gleichzeitig. Allein die wartenden Folgestufen wurden angepasst. J0 bleibt unter derselben Job-ID `1092024` und im ursprünglichen Run erhalten. Vor der Umstellung wurden 581 gespeicherte J0-Ergebnisse per SQLite-Backup gesichert; nach der Umstellung waren diese 581 Zeilen unverändert vorhanden und eine weitere Vorhersage hinzugekommen. Der Originalcode und die Konfigurationen des laufenden Experiments bleiben bytegleich. Die unveränderte ursprüngliche Planbezeichnung im Laufmanifest ist historisch; die neue reine Ablaufsteuerung und ihre Dateihashes sind separat unter `operations/` sowie `parallel_cpu_activation_20261129T232307259517Z.json` im Einreichungsordner dokumentiert.

Am 30.11.2026 um 00:35 Uhr (Europe/Berlin) wurde auf ausdrücklichen Nutzerwunsch das Parallelitätslimit von CPU-Array `1092032` von vier auf **neun** erhöht. Die fünf zusätzlichen Aufgaben benötigen zehn CPU-Kerne und 40 GiB RAM. Die erneute Prüfung ergab 50 noch nicht zugeteilte CPU-Kerne und rund 369 GiB noch nicht zugeteilten RAM auf `minor`; auch die gemeldeten physischen Freispeicherwerte ließen konservativ zwölf zusätzliche Aufgaben mit jeweils zwei CPUs und 8 GiB zu. Es wurde ausschließlich `ArrayTaskThrottle=9` geändert. J0-Startzeit, Neustartzähler, Ressourcen, Kommando und das ursprüngliche Laufmanifest blieben nachweislich unverändert. Die Kapazitätsdaten und Vorher-/Nachher-Belege stehen in `artifacts/pilot_launch/20261129T223512Z/cpu_throttle_update_20261129T233539Z.json`. Die früheren Vierer-Limits oben und im ursprünglichen Starter sind historische Einreichungswerte.

Damit dürfen Entities und alle acht QA-Teile gleichzeitig laufen. CPU-Signale benötigen keine J0-Vorhersagen. Nach J0 läuft die GPU-Stufe parallel zu noch laufenden QA-Teilen. JE beginnt erst nach der vollständigen, geprüften Zusammenführung. Nach der GPU-Stufe wird die große GPU freigegeben und erst für JE neu angefordert. QAFactEval nutzt weiterhin seine eingerichtete Umgebung mit `torch==1.6.0+cpu`; zusätzliche GPUs beschleunigen diesen CPU-Worker nicht automatisch.

Bei der Ressourcenprüfung vor dem Start waren alle zwölf `minor`-GPUs (sechs RTX 2080 Ti, vier GTX 1080 Ti, zwei RTX 2080) bereits zugeteilt, während CPU-Kapazität frei war. Deshalb verwendet der erste Pilot die bereits geprüfte A6000-Umgebung für alle GPU-Komponenten und die freien `minor`-CPUs für die acht QA-Teile. Modell-Dtypes und Verifier-Einstellungen bleiben damit wie in der bisherigen Clusterkonfiguration. Die unbegrenzte Anzahl erlaubter `minor`-Aufträge bedeutet keine sofortige Verfügbarkeit beliebig vieler GPUs.

Jeder Verifier-Teil besitzt eine eigene SQLite-Datei für Wiederaufnahme und einen Beleg mit Eingabe-IDs, Prüfsummen, Modell-/Code-/Softwareidentität sowie tatsächlicher Hardware. Fehlende oder doppelte Teile, andere Eingaben, Modellrevisionen, Methoden oder Bibliotheksversionen verhindern JE. Nur die ausdrücklich aktivierte Übertragung eingefrorener Scores zwischen CPU-/GPU-Hardware ist erlaubt: Hardwareinformationen bleiben erhalten, Cache-Schlüssel enthalten weiterhin die vollständige Produzentenidentität. Es findet keine Neuberechnung oder fingierte Gleichsetzung der Umgebungen statt. Gleiche IDs und Eingabeprüfsummen werden für beide Judge-Bedingungen geprüft.

Einreichung im Projektverzeichnis:

```bash
bash scripts/submit_pilot_stages.sh
```

Der eingefrorene ursprüngliche Starter legt zunächst die alte Reihenfolge an. Die separat geprüfte Umschaltung für den bereits laufenden Piloten ist in [operations/README.md](operations/README.md) dokumentiert. Es werden keine falschen J0-Abschlussdateien erstellt und keine Identitätsprüfungen abgeschaltet. Die CPU-Steuerung prüft dieselben Modell-/Code-/Software-/Datensatzidentitäten und schreibt das unveränderte Partformat, das die spätere ursprüngliche Zusammenführung verarbeitet.

`artifacts/pilot_launch/<UTC-Zeitstempel>/submission.json` enthält die Job-IDs und Abhängigkeiten; `run.json` verweist ab Erstellung auf den übergeordneten, wiederaufnehmbaren Pilotlauf. Nach der Signalstufe enthält dessen `features_snapshot/` sämtliche festgehaltenen Signale samt Produzentenbelegen. `predictions.jsonl`, `metrics.json`, `comparison.json` und `conflict_analysis/` entstehen im selben übergeordneten Lauf. `pilot --stop-after judge_only`, `pilot-score` und `pilot --resume-run ... --use-signal-parts` sind die zugrunde liegenden Stufen. Der bisherige sequenzielle `pilot`-Befehl bleibt verfügbar.

Aufräumen am 29.11.2026: Der abgebrochene lokale QA-Download wurde entfernt; die früheren lokalen Zweikomponenten-Prüfungen einschließlich originaler `dev.jsonl` sind nach Inhaltsprüfung unter `artifacts/archive/readiness_local_20261129.tar.gz` archiviert. Die vollständigen Clusterprüfungen bleiben lokal in `artifacts/readiness_cluster/` und auf dem Cluster in `artifacts/readiness/`. Auf dem Cluster wurden entpackte QA-Installerarchive entfernt und alte Setup-Protokolle nach `artifacts/archive/setup_logs_20261129/` verschoben. Gewichte, Umgebungen, Rohdaten des Piloten, Auswahlmanifeste und Originalergebnisse bleiben erhalten. Die Cleanup-Protokolle liegen unter `artifacts/archive/cleanup_*_20261129.json`.


## Entscheidungen und literaturbasierte Auswahl

Stand: 29.11.2026. Untersucht wird die Unterstützung durch die **bereitgestellte Source**. Externe Webwahrheit und Retrievalqualität sind andere Prüfaufgaben. Die aktuelle Pilotentscheidung umfasst sechs Komponenten; deren zusätzlicher Nutzen ist eine Forschungsfrage und noch kein Ergebnis. Die Methodenfamilien wurden aus den gefundenen Verfahren beschrieben, nicht als Suchfilter vorgegeben.

### Herkunft der Recherche und Stand der Belege

Ausgangspunkt waren das gemeinsam präzisierte Auswahlprotokoll und die vom Nutzer eingebrachten Consensus-Ergebnisse. Der erhaltene [Recherchebeleg vom 28.11.2026](docs/literature/recherche_belege_2026-11-28.json) erfasst **34 Methoden-, Signal- und Kontextkandidaten** mit Originalpaper, Autorenrepository, gelesenen Abschnitten, offenen Fragen und Prüfsummen. Laut diesem Beleg wurden Methoden-/Aufgabenabschnitte und Dokumentation gelesen; das ist keine vollständige Replikation und kein Nachweis, dass der Verfasser der Masterarbeit selbst alle Paper vollständig gelesen hat.

Die [ursprüngliche Protokollfassung](docs/literature/selection_protocol_2026-11-28.md) bleibt als historische Arbeitsfassung erhalten. Sie enthält noch offene Rahmenbedingungen und teilweise ungeprüfte orientierende Literatur. Die nachstehenden Entscheidungen präzisieren diesen Stand für den aktuellen Claim–Source-Piloten. Behauptete Suchhandlungen eines fremden KI-Systems werden nicht als eigene Datenbanksuchen übernommen. Es wird keine vollständige systematische Literaturabdeckung oder PRISMA-Konformität beansprucht.

Am 29.11.2026 wurden die 34 angegebenen Verlags-/Publikationsseiten und 34 Autoren-READMEs erneut auf Erreichbarkeit und Metadaten geprüft: **65 von 68 Abrufen erfolgreich**, drei Verlagsabrufe mit HTTP 403 offen. [Quellenprüfungsprotokoll](docs/literature/source_checks_2026-11-29.json). Das ist eine Metadaten-/Dokumentationsprüfung, keine erneute vollständige Lektüre aller Paper und kein Ladetest aller Checkpoints. Nur die sechs eingerichteten Komponenten besitzen zusätzlich die dokumentierten echten Modelltests. Gesperrter Abruf bedeutet fehlenden aktuellen Nachweis, nicht Nichtexistenz von Paper oder Code.

**Korrektur des älteren Prüfstands:** RefChecker ist als *Knowledge-Centric Hallucination Detection*, EMNLP 2024, veröffentlicht ([Publikation](https://aclanthology.org/2024.emnlp-main.395/)). Der frühere Hinweis auf ausschließlich ungeklärten Preprint-Status ist damit überholt.

### Kriterien und Begründung

Die Pflichtkriterien P1–P5 sind projektspezifische Anforderungen. C1–C5 fassen die beschreibenden Vergleichsdimensionen des historischen Protokolls für diese Übersicht zusammen; sie ersetzen dessen ursprüngliche V1–V12-Kennungen nicht. Es gibt keine nachträglich erfundene gewichtete Punktzahl oder aus unvergleichbaren Paper-Ergebnissen berechnete Rangliste. Gegenüber dem Arbeitsprotokoll sind der Pilotfokus Claim–Source, die drei nominalen Originalklassen und die Clusterumgebung inzwischen konkret festgelegt; die abgestufte Langantwortbewertung bleibt eine spätere Erweiterung.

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
| **C4 Aufwand und Reproduzierbarkeit** | Modellgröße, Umgebungen, Laufzeiten und externe Dienste; Commits und Modellrevisionen festhalten. | Gemessene Einrichtbarkeit stützt die Pilotwahl. Laufzeiten mit Cache sind keine reinen Inferenzbenchmarks. |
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
| [MiniCheck-Flan-T5 / RoBERTa / DeBERTa](https://aclanthology.org/2024.emnlp-main.499/) – EMNLP 2024 | [ja](https://github.com/Liyan06/MiniCheck) (D); Gewichte eingerichtet (T) | Gelernter Dokument–Claim-Klassifikator; Flan-T5 | Grounding-Dokument + ein Satz/Claim. | Supportscore 0–1; keine kalibrierte Dreiklassenwahrscheinlichkeit | HF-Checkpoint; native Predict-Formatierung; GPU getestet | GEWÄHLT: kompakter direkter Supportprüfer als Ausgangspunkt. Kein frei generierender LLM-Judge; nicht auf Summaries beschränkt. |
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

**Ergebnis der Auswahl:** MiniCheck und AlignScore bilden zwei direkte, unterschiedlich trainierte Unterstützungsschätzer. QAFactEval ergänzt den QA-Prüfweg, RefChecker eine explizite relationale Zerlegung. Entitätspräsenz und MiniLM-Cosinus sind günstige partielle Hinweise. Diese Kombination wurde technisch eingerichtet, weil sie unterschiedliche, dokumentierbare Ausgaben bei konstantem Source-Zugriff liefert. Ob diese sechs Komponenten gemeinsam besser sind oder AlignScore zusätzlich zu MiniCheck nützt, muss die Auswertung/Ablation zeigen. Eine andere Familie allein ist kein Nachweis zusätzlicher Information.

**Konkrete Projektvarianten:** AlignScore nutzt den expliziten NLI-Kopf und unsere Fensteraggregation, nicht unverändert das originale `nli_sp`-Wrapperverfahren. RefChecker nutzt den originalen Mistral-Extractor, einen offenen NLI-Checker und eine dokumentierte Projektaggregation. Entity-Präsenz ist eine von der Literatur motivierte Projekt-Heuristik; MiniLM nutzt den gewählten HF-Checkpoint. Diese Anpassungen sind keine vollständigen Replikationen der jeweiligen Papers. MiniCheck ist trotz T5-Architektur ein trainierter Dokument–Claim-Klassifikator, kein frei generierender Qwen-artiger Judge.

**Literaturbasis der Begründung:** TRUE (Honovich et al., NAACL 2022) und QAFactEval (Fabbri et al., NAACL 2022) motivieren die Untersuchung unterschiedlicher QA-/NLI-Prüfwege. SummaC (Laban et al., TACL 2022) begründet die Aufmerksamkeit für Granularität und Aggregation. Die Originalarbeiten zu MiniCheck, AlignScore und RefChecker begründen die jeweiligen Modellaufgaben. Nan et al. (EACL 2021) motivieren Entitätskonsistenz, Sentence-BERT (Reimers & Gurevych, EMNLP-IJCNLP 2019) die Embedding-Ähnlichkeit; die konkreten spaCy-/MiniLM-Checkpoints sind Implementierungsentscheidungen. Keine dieser Quellen beweist die Komplementarität unseres konkreten Ensembles auf VitaminC.

### Datensätze: Kriterien, Literatur und Ergebnis

Geprüft werden: (D1) vorhandenes Claim/Zieltext–Source-Paar, (D2) Übereinstimmung zwischen Labeldefinition und tatsächlich sichtbarer Evidenz, (D3) verfügbare Labels und Granularität, (D4) getrennte Trainings-/Entwicklungs-/Testdaten, (D5) Umfang und tatsächliche Zieltextlänge, (D6) Herkunft, Versionen und Überschneidungen sowie (D7) dokumentierte Nutzungsmöglichkeiten. Eine lange Source ist kein Nachweis einer langen Antwort. Referenzlabels eines Benchmarks werden nicht aus Verifier-Mehrheiten erzeugt.

Die Größen sind Literatur-/Autorenrelease-Angaben, keine neue Vollzählung sämtlicher Ressourcen. Datenfilter und Einheiten sind genannt. Die Dreiklassen-Pipeline arbeitet mit **VitaminC**. Für die Verifier-Auswahl gibt es eine separate, binär gelabelte LLM-AggreFact-Dev-Stichprobe.

| Datensatz / Originalquelle | Labels / Einheit / Umfang | SFT und DPO | Ergebnis nach den Kriterien |
|---|---|---|---|
| [VitaminC, Schuster et al., NAACL 2021](https://aclanthology.org/2021.naacl-main.52/) | Claim–Evidenz; SUPPORTS/REFUTES/NEI. Gesamt 370.653 Train / 63.054 Dev / 55.197 Test. Nur `real`: **248.953 / 42.290 / 34.481**. | Passender Dreiklassen-Trainingspool; DPO-Paare erst aus Judge-Antworten auf identische Trainingsprompts erzeugen. | **Aktiv gewählt:** direktes Paarformat, drei native Klassen, kontrastive Evidenz, offizielle Splits. `real` bezeichnet Revisionen; Claims sind konstruiert. |
| [FEVER, Thorne et al., NAACL 2018](https://aclanthology.org/N18-1074/) | 185.445 Claims; drei Klassen; Gold-Evidenz für SUPPORTS/REFUTES. | Nach dokumentierter Evidence-Aufbereitung möglich. | Zurückgestellt: kein vollständig unmittelbar gegebenes Paarformat für alle Klassen; NEI nicht über leere Quellen trivial erkennbar machen. Kein zusätzlicher Hauptdatensatz nötig. |
| [SciFact, Wadden et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.609/) / [Autoren-Paarfassung](https://huggingface.co/datasets/allenai/scifact_entailment) | Original 1.409 Claims; Pair-Release 919 Train / **340 Validation-Paare** mit Abstract und Verdict. | Technisch möglich, hier als spätere Transferprüfung zurückhalten. | Vorgemerkt: andere Domäne, drei Klassen. 340 Paare sind nicht 340 unabhängige Claims; Autoren-Validation als eigener externer Test nur ohne Tuning. |
| [TRUE, Honovich et al., NAACL 2022](https://aclanthology.org/2022.naacl-main.287/) | Elf standardisierte Teilmengen; binär konsistent/inkonsistent. Rund 105.000 Zeilen als Summe der in Paper-Tabelle 2 genannten Auswertungspools, kein einheitlicher Train-Split. | Die für Evaluation reservierten Teilmengen nicht zum Fine-Tuning verwenden. | Gezielte spätere Teilmengen, kein pauschaler zusätzlicher unabhängiger Benchmark: TRUE-VitaminC stammt aus **VitaminC-Dev**. |
| [SummaC Benchmark, Laban et al., TACL 2022](https://aclanthology.org/2022.tacl-1.10/) | Sechs Dokument–Summary-Sammlungen, binär; Paper-Tabelle 1: **5.617 Val / 5.212 Test**. | Benchmark hat Val/Test; native separate Trainingsressourcen einzelner Komponenten gesondert betrachten. Keine fertigen Judge-DPO-Paare. | Vorgemerkt: vollständige mehrsätzige Texte. FRANK-Test 1.575 + SummEval-Test 850 nach Paperfassung als geplante spätere Auswahl. Aufbereitungs-/Labelversion pinnen. |
| [LLM-AggreFact / MiniCheck, Tang et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.499/) / [Autorenrelease](https://huggingface.co/datasets/lytang/LLM-AggreFact) | Binär supported/not supported; aktualisierte Elf-Quellen-Fassung 30.420 Dev / 29.320 Test. | Herausgeber untersagen Pretraining/Fine-Tuning dieser Benchmarkdaten, also auch DPO. | **Gewählt für die Verifier-Auswahl:** ClaimVerify und TofuEval-MeetingBank aus Dev. Binäre Unterstützung; Auswertung getrennt nach Teilbenchmark. |
| [TrueTeacher, Gekhman et al., EMNLP 2023](https://aclanthology.org/2023.emnlp-main.127/) / [Daten](https://huggingface.co/datasets/google/trueteacher) | Rund 1,4 Mio. modellgenerierte Zusammenfassungen, automatisch binär annotiert; Artikel über CNN/DM-ID ergänzen. | Für ein binäres Trainingsziel geeignet; negatives Label nicht beliebig REFUTES oder NEI zuordnen. Judge-DPO-Paare extra erzeugen. | Spätere Trainingsoption für eine erweiterte Textbewertung; aktuell nicht nötig und kein menschlich annotierter Ersatz für den Abschlusstest. |
| [RAGTruth, Niu et al., ACL 2024](https://aclanthology.org/2024.acl-long.585/) | RAG-Antworten mit Halluzinationsspans, native Aufgabe breiter als Einzelclaim-Verifikation. Historischer eigener Audit: 17.790 Rohantworten; Filterstand im Audit. | Nach gesonderter Konversion möglich; entspricht nicht unverändert unserem Dreiklassenziel. | Auf Nutzerentscheidung durch VitaminC ersetzt. Grund ist Aufgabenpassung, nicht behauptete generelle Ungeeignetheit oder schlechte Qualität. |
| [TofuEval, Tang et al., NAACL 2024](https://aclanthology.org/2024.naacl-long.251/) | Dialogzusammenfassungen mit Satzannotation; historischer Audit rekonstruierte 1.776 gültige Antworten aus 100 Quellen, einschließlich Model-Extra. | Erst nach geprüfter Satz-/Antwortaggregation; keine fertigen DPO-Ziele. | Zurückgestellt: frühere Anforderung ≥8 Sätze und ≥200 Wörter ergab **0 Fälle**. Das ist keine Aussage gegen eine spätere Kurztext-/Claim-Verwendung. |
| [UniSumEval](https://aclanthology.org/2024.findings-emnlp.227/) und [DiverseSumm](https://aclanthology.org/2024.naacl-long.32/) | Historisch auf vollständige Antwortannotation und tatsächliche Antwortlänge geprüft; geprüfte DiverseSumm-Aufbereitung: [Wan et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.442/). | Keine aktuellen Trainingsdaten; projektspezifische Aufbereitung wäre erforderlich. | Kontextressourcen für das spätere Langtextziel; momentan kein weiterer Adapter. Das Wort `long` in Metadaten kann die Source bezeichnen. |

Der [historische Datenprüfbericht](docs/literature/data_pilot_audit_2026-11-29.txt) und seine [Längenstatistik](docs/literature/data_length_statistics_2026-11-29.json) dokumentieren die damaligen Filter, Zähleinheiten und Grenzen. Die damalige RAGTruth-Stichprobe wurde **nicht** zum aktuellen Datensatz erklärt. Weitere dort gesichtete Alternativen (LongEval, StorySumm, FaStFact, RAGChecker, FABLES) bleiben historische Kontextressourcen, keine aktiv eingesetzten Benchmarks.

**Überschneidungen:** TRUE und SummaC enthalten beide FRANK und SummEval; TRUE-MNBM und SummaC-XSumFaith verwenden dieselbe zugrunde liegende XSum-Annotationssammlung. Auch LLM-AggreFact übernimmt vorhandene Quellen. Gleiche Rohtexte mit anderer Binarisierung oder Filterung sind keine neuen unabhängigen Testfälle. Für eine Studie eine Fassung wählen, Quell-/Claim-IDs und Texte abgleichen und Teildatensätze getrennt berichten. Die SummaC-Zahlen oben gelten ausdrücklich für die Paperfassung; sie sind kein Versprechen identischer Zahlen in jeder späteren Konversion. Original-SummEval besitzt 1–5-Konsistenzbewertungen; die binären Benchmarks verlieren diese Abstufung ([SummEval-Paper](https://aclanthology.org/2021.tacl-1.24/)).

Auf VitaminC und SciFact bleiben die drei Klassen erhalten. Für binäre TRUE-/SummaC-Zusatztests wird nur zur Auswertung SUPPORTS gegen die beiden übrigen Klassen zusammengefasst; aus einem negativen binären Label wird kein REFUTES- oder NEI-Trainingsziel erfunden.

### Getroffene Festlegungen und weitere Studienplanung

| Status | Festlegung | Grund |
|---|---|---|
| Aktiv | VitaminC-only, 1.000 reale Testpaare; J0 und JE; drei unveränderte Labels | Vom Nutzer festgelegt; direkte Claim–Source-Prüfung und Trennung von Widerspruch/fehlender Evidenz. |
| VitaminC-Pilot | Qwen3.5-4B; sechs festgelegte Verifier/Hilfssignale; Originalcheckpoints, getrennte Umgebungen | Konkrete reproduzierbare Pilotimplementierung; kein nachgewiesen optimales Ensemble. |
| Aktiv | Gleiche Evidenz, gleicher Judge und Generierungsparameter; ausschließlich finale Scores + Skala im Prompt | Signalzugabe als beabsichtigte Variation; keine Verfahrens-/Stärkenbeschreibungen oder Goldlabels in der Eingabe. |
| Aktiv | Rohwerte unverändert speichern; QAFactEval nur für den Prompt fest mit clip(raw/5,0,1) skalieren; missing = null | Interpretierbarer Eingang ohne aus Testdaten geschätzte Skalierung; echte 0 bleibt 0. |
| Neu implementiert | Konfliktanalyse der realen Signale; primär MiniCheck/AlignScore; keine künstlichen Scoreänderungen | Natürliche Uneinigkeit messen, nicht voraussetzen; Hilfssignale sind keine Gegenstimmen. |
| Aktiv für neue Judge-Läufe | Qwen3.5-9B, eigenes Profil und feste Modellrevision | J0 und JE eines neuen Vergleichs verwenden denselben 9B-Checkpoint. |
| Planungsbudget, noch nicht als Datensatz angelegt | RQ1: 2.000 VitaminC-Dev-Fälle zur Entwicklung, 5.000 reservierte reale Testfälle; drei Prompts J0 / Scores / Scores+Skala bei festen Gewichten | Zusatznutzen der Signale und der Skaleninformation getrennt untersuchen. |
| Planungsbudget, noch nicht trainiert | RQ2: zunächst 10.000 reale Train-Fälle, dieselben Dev-Daten und derselbe finale Test; Base gegen SFT | Trainierte Kompetenz bei konstanten Testfällen prüfen. Zusätzliche strukturierte Semantik-/Beurteilungsziele fehlen in nativen Benchmarks und müssen aufbereitet werden. |
| Spätere reservierte Optionen | SciFact und SummaC-FRANK/SummEval; ggf. anderer TRUE-Bestandteil wie DialFact für Transfer/RQ4 | Andere Domäne/Textart; zunächst kein Tuning auf diesen Fällen. Keine pauschale lange-Antwort-Garantie. |
| Später | DPO in RQ3; Präferenzpaare aus zulässigem Trainingspool mit identischem Prompt und zwei Judge-Antworten | Kontrastive VitaminC-Evidenzpaare sind noch keine DPO-Paare; Präferenzen nicht aus Verifier-Mehrheiten erfinden. |

Der finale gemeinsame RQ1-/RQ2-Test wird erst nach Abschluss aller betreffenden Prompt-/Trainingsentscheidungen ausgewertet. Die 1.000 Pilotfälle und ihre Artikel dienen anschließend nicht als unberührter Abschlusstest. Fehlerarten und Konfliktrate auf einem untersuchten Piloten dürfen die Entwicklungsarbeit informieren, aber nicht als final bestätigter Effekt ausgegeben werden. Die aktuelle Pilotkonfiguration bereitet die vorgeschlagenen Train-/Dev-/Final-Splits noch nicht vor.

### Auswahl-Split für das Verifier-Profiling

Der Auswahl-Split verwendet ausschließlich die Datei `data/dev-00000-of-00001.parquet` aus der LLM-AggreFact-Revision `981dfd0bd8e58e7238a9ab92b2e6ea44bce918e4`. ClaimVerify enthält Claims aus suchgestützter Antwortgenerierung. TofuEval-MeetingBank enthält Aussagen aus Meeting-Zusammenfassungen und die zugehörigen Transkripte. Beide Mengen werden separat ausgewertet. Das native Goldlabel bleibt binär (`1` gestützt, `0` nicht gestützt). Die Benchmarkbedingungen erlauben Evaluation und schließen Pretraining, SFT und DPO aus. [Offizielle Datensatzkarte](https://huggingface.co/datasets/lytang/LLM-AggreFact), [MiniCheck-Paper](https://aclanthology.org/2024.emnlp-main.499/)

| Teilbenchmark | Dev-Paare | Dev-Quellgruppen | Gleich gelabelte Duplikate entfernt | Gezogene Paare | Gezogene Quellgruppen | Label 1 | Label 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ClaimVerify | 1.093 | 740 | 1 | 250 | 172 | 191 | 59 |
| TofuEval-MeetingBank (`TofuEval-MeetB`) | 1.607 | 35 | 4 | 250 | 5 | 226 | 24 |

- **Quellgruppen und Ziehung.** Die Gruppenkennung ist der SHA-256-Hash der vollständigen Source nach Unicode-NFKC, Casefolding und Vereinheitlichung von Leerraum. Mit Seed `20261129` werden ganze Gruppen ausgewählt. Die Regel sucht die Gruppenkombination möglichst nahe an 250 Paaren (höchstens 25 Abweichung) mit beiden Labels. Es gibt keine Klassenquote. MeetingBank umfasst fünf Quellgruppen. Ergebnisse sollten auf Quellgruppenebene betrachtet werden, weil viele Claims aus demselben Transkript stammen.
- **Überschneidungen.** Der Abgleich aller 2.700 Kandidaten ergab null exakte Treffer bei normalisierten Claims, Sources oder Paaren gegenüber 1.000 bereits vorbereiteten VitaminC-Pilotfällen, zehn VitaminC-Entwicklungsfällen und 14.395 veröffentlichten synthetischen MiniCheck-Trainingspaaren (C2D/D2C). Zwischen ClaimVerify und MeetingBank gab es null gemeinsame normalisierte Claims oder Sources. Die Routine schließt bei einem Treffer alle Paare der betroffenen Quellgruppe aus. Doppelte Paare mit gleichem Label werden einmal gezählt. Widersprüchliche Labels zum selben Paar würden zum Ausschluss der zugehörigen Gruppe führen. Solche Fälle wurden hier nicht gefunden. [MiniCheck-Trainingsdaten](https://huggingface.co/datasets/lytang/C2D-and-D2C-MiniCheck)
- **Reichweite des Abgleichs.** Die Prüfung deckt exakte Texttreffer nach Normalisierung ab. Paraphrasen, andere Ausschnitte derselben Ursprungsquelle und weitere Trainingskorpora wie ANLI wurden nicht auf Zeilenebene abgeglichen. Der LLM-AggreFact-Testsplit wurde weder geladen noch ausgewertet. Der Auswahl-Split dient der explorativen Verifier-Auswahl. Die MiniCheck-Arbeit nutzte die Validierung von LLM-AggreFact bereits zum Vergleich von Entscheidungsschwellen. [MiniCheck, Anhang A.1](https://arxiv.org/html/2404.10774#A1.SS1)

Die reproduzierbare Auswahl liegt lokal in `artifacts/aggrefact_selection/selection.jsonl`. `manifest.json` berichtet die Ausschluss- und Trefferzahlen und speichert das Release, den Seed sowie die Dateiprüfsummen. Die Daten bleiben außerhalb des Git-Verlaufs. Erneute Erzeugung mit freigeschaltetem Hugging-Face-Zugang und den vorhandenen VitaminC-Referenzartefakten:

```bash
.venv/bin/python operations/prepare_aggrefact_selection.py
```

Der Export hält binäre Labels für das Verifier-Profiling und die separate AggreFact-Judge-Auswertung bereit. Die VitaminC-Pipeline verwendet weiterhin die drei ursprünglichen Labels.

### Dev-Profiling der sechs Signale

Die Profiling-Aufträge lesen die eingefrorenen 500 Dev-Paare und die daraus abgeleiteten Fehlertyp-Proben. Das Eingabemanifest und die Prüfsumme sind Startvoraussetzungen. Die Verifier sehen pro Paar den Claim und die vollständige Source. Goldlabels werden erst bei der Auswertung verwendet. Qwen läuft in diesem Schritt nicht.

Auf dem Cluster liegt der Lauf unter `artifacts/aggrefact_profile/dev-656856b2/`. Auf `minor` wurden QAFactEval und Entity-Präsenz als CPU-Aufträge eingereicht (Dev `1092587`, `1092588`, Proben `1092594`, `1092595`). MiniCheck, AlignScore, Similarity und RefChecker verwenden GPU-Aufträge auf `major` (Dev `1092589`, Proben `1092596`). Die auf `worker-minor-2` vor Programmbeginn abgebrochenen Teile 4–9 des Dev-QA-Arrays werden durch `1092608` fortgesetzt. Der Probe-Entity-Job wurde erfolgreich als `1092600` wiederholt. Der Folgejob `1092612` prüft die vollständige Abdeckung und schreibt `analysis/report.md` sowie `analysis/metrics.json`. Pro Auftrag werden Eingabe- und Score-Prüfsummen, Modellrevisionen und Laufzeitumgebung protokolliert. SQLite-Caches halten bereits berechnete Signale zwischen Wiederholungen fest.

Der Wiederholungsjob `1092614` behandelt ausschließlich dokumentierte Tokenlimit-Fehler in den GPU-Signalen. Er versucht überlappende Fenster von 60, 30, 15 und 7 Wörtern, jeweils mit vollständiger Abdeckung des Quelltexts. Bei einem gekappten RefChecker-Extraktor ist ein Versuch mit 4.096 Ausgabetokens vorgesehen. Die Originaldaten, Originalscores und Produzentenbelege bleiben in den separaten Laufdateien verfügbar. Der Bericht ordnet erfolgreiche Nachberechnungen anhand der Originalprüfsummen zu.

Die Auswertung erfolgt getrennt für ClaimVerify und MeetingBank. ClaimVerify nutzt fünf gruppierte Folds, MeetingBank hält je ein Transkript zurück. Pro Fold werden die Schwellen auf anderen Dev-Quellgruppen nach Balanced Accuracy gewählt. Die logistische Regression benutzt dieselben Folds mit Imputation und Skalierung aus den jeweiligen Anpassungsgruppen. Sie dient der Auswertung des Zusatzwerts von Scores. Die Sprachmodelle und Verifier werden dabei nicht trainiert.

- AUROC und Average Precision je Signal auf verfügbaren Rohscores. TPR/TNR aus den jeweils zurückgehaltenen Dev-Quellgruppen mit Coverage und Absenkung durch fehlende Entscheidungen.
- Spearman-Rangkorrelation, Fehlerübereinstimmung und Cohen-κ auf den jeweils gemeinsam verfügbaren Paaren. Konflikte zwischen den vier Unterstützungsverifiern und Uneinigkeit aller sechs Schwellenentscheidungen werden getrennt berichtet.
- Logistische Regression mit allen sechs Scores und sechs Varianten mit je einem ausgelassenen Signal. Die Komplementaritätsrate verwendet das beste Einzelsignal je Anpassungsfold als Referenz.
- 298 gezielte Einzeländerungen an gestützten Dev-Claims, 48 Datumsänderungen und 50 Beispiele pro anderem Typ. Die ursprüngliche Source bleibt erhalten. Die Probenlabels folgen aus der Konstruktion und wurden nicht unabhängig doppelt annotiert. Mehrere Varianten können sich eine Quelle oder einen Elternclaim teilen. Numerische IDs sind Teil des Zahlentyps. Eine Negationsprobe unter »determine if« ergibt bei der Sichtprüfung keinen eindeutigen Labelwechsel. Sie bleibt im Rohdatensatz. Die Fehlertyp-Matrix umfasst 297 Proben, darunter 49 Negationen.
- Verteilung der Rohscores, Anteil nahe den Skalenenden und gemessene Zeit pro Beispiel mit Median und 95. Perzentil. Ein erster Aufruf kann verzögertes Modellladen enthalten.

Die Proben sind zusammen mit ihren Elternclaims zu prüfen. Die für den Elternclaim gehaltene Schwelle gilt für seine Varianten. [Godbole et al., Verify with Caution](https://aclanthology.org/2025.findings-acl.1175/)

**Abschluss des Dev-Profilings am 1. Dezember 2026.** Der erzeugte Bericht unter `artifacts/aggrefact_profile/dev-656856b2/cpu_window_retry/analysis/report.md` umfasst 250 ClaimVerify- und 250 MeetingBank-Paare. Die Fehlertyp-Matrix verwendet 297 der 298 ausgewerteten Proben. Der Testsplit blieb unberührt. Für alle 74 Kontextlimit-Fehler liegen Ergebnisse aus der Nachberechnung auf `minor` vor. Die verwendeten Modellrevisionen sind in den Belegen fixiert. Der Abschlussauftrag `1093957` nutzte die gespeicherten Scores aus `1093732` und drei parallel berechnete RefChecker-Scores aus `1093958`, deren Produzentenkennung beim Schreiben in den Cache übereinstimmte. Konfiguration, Startskripte, Score-Prüfsummen und Fenstergrößen liegen unter `cpu_window_retry/`. Der separate GPU-Auftrag `1092614` wurde nach Abschluss der CPU-Nachberechnung abgebrochen.

Die gruppiert kalibrierten Unterstützungsverifier widersprachen sich bei 167/250 ClaimVerify- und 179/250 MeetingBank-Paaren. MiniCheck und AlignScore allein widersprachen sich bei 56/250 beziehungsweise 66/250 Paaren. MiniCheck verbesserte die logistische Score-Kombination in beiden Teilbenchmarks. AlignScore trug in ClaimVerify mehr bei. Similarity lieferte in MeetingBank den größten gemessenen zusätzlichen AUROC-Beitrag. Die Auswertung auf fünf MeetingBank-Transkripten dient der explorativen Verifier-Auswahl.

### Qwen3.5-9B für neue Judge-Läufe

`operations/qwen35_9b.yaml` legt `Qwen/Qwen3.5-9B` in Revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` für CUDA mit BF16 und 1.024 Ausgabetokens fest. Das eigene Modell-Lock fixiert diesen Judge und die Versionen der sechs Signale. Lauf- und Artefaktverzeichnisse für 9B sind getrennt. Das historische 4B-Profil bleibt zur Reproduktion des VitaminC-Piloten verfügbar. Modellarchitektur und Chat-Tokenizer wurden geprüft. Ein 9B-GPU-Lauf steht aus. [Offizieller Qwen3.5-9B-Checkpoint](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

```bash
.venv/bin/python -m factcheck --config operations/qwen35_9b.yaml doctor
```

### Judge-Vergleich auf LLM-AggreFact Dev

Die Profile `operations/aggrefact_judge.yaml` (9B) und `operations/aggrefact_judge_4b.yaml` (4B) verwenden dieselben 500 Dev-Paare, dieselben Prompts und das binäre JSON-Schema. J0 erhält Claim und Source. JE erhält zusätzlich die sechs gespeicherten Verifier-Scores. Beide Modelle werden in BF16 auf RTX A6000 mit höchstens 1.024 Ausgabetokens verglichen.

`operations/aggrefact_judge_9b_cpu.yaml` misst die Urteilszeit des 9B auf zehn dieser Paare, je fünf aus ClaimVerify und MeetingBank. Beide Bedingungen laufen auf denselben zehn Paaren. Modellvorbereitung und Ladezeit werden separat protokolliert. Der Runner speichert pro Urteil Laufzeit, Rohantwort und Formatstatus sowie die Zuordnung zur eingefrorenen Dev-Auswahl.

### Konfliktanalyse im Pilot

Der Ablauf bleibt J0 → sämtliche Verifier → JE. Nach dem vollständigen Signalpass entstehen erstmals die Konfliktdateien; nach JE werden sie um gepaarte Judge-Ergebnisse ergänzt. Es werden **keine zusätzlichen Modellaufrufe** benötigt und keine Analysefelder dem Judge gezeigt.

| Festlegung | Bedeutung |
|---|---|
| Primärer Vergleich | MiniCheck und AlignScore: beide liefern im aktuellen Adapter einen rohen Supportscore 0–1. QAFactEval und RefChecker bleiben im Judge-Ensemble, erhalten hier zunächst keine ungeprüfte binäre Entscheidungsregel. |
| Referenzprojektion | Nur für diese Diagnose: SUPPORTS gegen {REFUTES, NOT ENOUGH INFO}. Die drei Originalreferenzen und alle Judge-Metriken bleiben erhalten. |
| Schwelle | Je Verifier 0,5, explizit **explorativ und nicht auf Pilotdaten kalibriert**. Höher/gleich bedeutet supported; niedriger bedeutet not_supported, nicht zwingend contradicted. |
| Unsicherheitszone | Je Verifier zusätzlich das geschlossene Intervall 0,45–0,55. Schwellenentscheidungen bleiben gespeichert; die zweite Konfliktrate berücksichtigt nur Paare außerhalb beider Zonen. Diese ±0,05 sind eine fest deklarierte diagnostische Konvention, keine kalibrierte Konfidenz. |
| Unterschiedliche Nenner | Rate = gegensätzliche Entscheidungen / Paare mit zwei verfügbaren vergleichbaren Scores. Für die eindeutige Rate müssen zusätzlich beide außerhalb der Zonen liegen. Nenner 0 ergibt null, nicht 0 %. |
| Fehlende/fehlerhafte Werte | missing, error, fehlender Eintrag, ok-ohne-Score und rohe Supportwerte außerhalb 0–1 werden separat gezählt. Sie werden nicht als Gegenstimme oder 0 verwendet. |
| Hilfssignale | Entity-Match und Cosinus werden mit Status/Rohwert erfasst, aber nicht in Support-Abstimmungen einbezogen. Ihre Skalen messen andere Eigenschaften. |
| Gemeinsamer Fehler | Alle explizit verglichenen Verifier verfügbar und gegen die binäre Referenz falsch; getrennt von Uneinigkeit berichten. „Falsch“ bedeutet hier gegen das Datensatzlabel, nicht manuell bestätigte Wahrheit. |
| Judge-Vergleich | J0 falsch/ungültig → JE richtig (improved); J0 richtig → JE falsch/ungültig (harmed); beide richtig; beide falsch/ungültig. Netto-Accuracy-Gewinn = (improved − harmed) / N. Das beweist kein Vertrauen in einen bestimmten Verifier. |
| Unsicherheit der Auswertung | Explorativer Bootstrap über ganze Artikelgruppen mit konfigurierter Stichprobenzahl und Seed; vollständige Nenner und Klassen-/Datensatzaufschlüsselung. Keine Mehrfachvergleichskorrektur. |
| Manuelle Sichtung | Bis zu 50 reproduzierbar zufällige Fälle plus bis zu 50 weitere Konfliktfälle, ohne doppelte IDs. Tatsächliche Zahlen werden berichtet. Die angereicherte Sichtungsdatei dient keiner Prävalenzschätzung; Originalreferenzen werden nicht automatisch geändert. |

Konfiguration: `conflict_analysis` in `configs/base.yaml`. Regeln werden ausschließlich auf gespeicherte **rohe** Scores angewendet; die Promptnormalisierung beeinflusst die Konfliktanalyse nicht. Neue Verifier kommen nur mit ausdrücklich definierter Supportregel in den Vergleich. Die aktuelle Regel gilt für rohe 0–1-Supportscores; andere Skalen benötigen eine gesonderte Operationalisierung. Entity-/Ähnlichkeitsbackends werden als solche abgewiesen. Regeln, Seed, Quelldateiprüfsummen und Analysecode werden protokolliert.

Im Pilotlauf entstehen:

```text
conflict_analysis/summary.json        Raten, Nenner, Artikel-Bootstrap, Muster, Klassen, Judge-Übergänge
conflict_analysis/examples.jsonl      Alle Fälle mit Originalreferenz, Scores und Diagnoseentscheidungen
conflict_analysis/review_sample.jsonl Reproduzierbare zufällige und konfliktangereicherte Sichtung
```

Nach einem abgeschlossenen Pilotlauf ist eine reine Nachauswertung ohne Modellladen möglich:

```bash
factcheck --config configs/pilot.yaml analyze-conflicts --run runs/PILOT_RUN
```

Sie prüft Eingaben, eingefrorene Features und Vorhersagezuordnung und schreibt nach `conflict_reanalysis/<analysis_hash>/`. Geänderte Analyseschwellen erzeugen eine andere Kennung; die ursprünglichen Pilotberichte bleiben erhalten. Auf dem Cluster wird auch die CPU-Nachauswertung über Slurm ausgeführt:

```bash
sbatch --gres=none --output=conflicts-%j.log scripts/cluster_conflicts.sh runs/PILOT_RUN
```

Dieser Auftrag lädt keine Modellgewichte. Für die Modellläufe bleiben die bisherigen Slurm-Vorgaben unverändert.

Die vorhandenen **zehn Entwicklungsfälle** wurden zusätzlich offline aus ihren bereits gespeicherten Originalausgaben ausgewertet (`artifacts/readiness_cluster/conflict_analysis/`): vier von zehn MiniCheck-/AlignScore-Paaren widersprechen sich bei Schwelle 0,5. Mit obiger Unsicherheitszone bleiben drei Konflikte unter neun eindeutigen Paaren. Das ist keine Konfliktrate des 1.000er-Piloten und kein Qualitätsnachweis; die zehn Fälle sind klein und nach Labels geschichtet. Für andere Benchmarks liegen noch keine eigenen Konfliktraten vor.

Die gespeicherten zehn Fälle lassen sich ohne neue Modellaufrufe nachauswerten:

```bash
python scripts/check_readiness.py --config configs/pilot.yaml --conflicts \
  --readiness-dir artifacts/readiness_cluster
```

Auf dem Cluster entfällt `--readiness-dir`, und die Konfiguration lautet `configs/cluster.yaml`. Der zehnteilige Diagnosetest ist getrennt vom 1.000er-Piloten. Die gespeicherten Signale und tatsächlich verwendeten Judge-Prompts werden vor dieser Nachauswertung abgeglichen; ungültiges JSON bleibt ein Fehler.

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
| 2a.1 | Konfliktanalyse | Aus gespeicherten Scores: vergleichbare Supportentscheidungen, fehlende/unklare Werte und referenzrelative Fehler |
| 2b | **JE: Judge mit Ensemble** | Dieselben 1.000 Beispiele: Claim + Source + gespeicherte Signale → derselbe Qwen → dasselbe JSON-Schema |
| 3 | Vergleich | Gepaarter Vergleich von J0 und JE; Format-/Klassifikationsmetriken und Judge-Übergänge nach Konfliktmuster |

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
conflict_analysis/         Konflikte, gemeinsame Referenzfehler, Nenner, Sichtungsstichprobe und Judge-Übergänge
features_snapshot/         festgehaltene Signale für die zweite Bedingung
manifest.json              Konfiguration, Code, Daten-/Modellversionen, Pakete, Hardware
pilot_manifest.json        Auswahl aller 1.000 IDs mit Originalklassen und Eingabeprüfsummen
source_snapshot/           Kopie der verwendeten eigenen Implementierung und Konfigurationen
```

Die beiden in `pilot_state.json` genannten Judge-Läufe speichern eigene SQLite-Ergebnisse, JSONL-Exporte, Rohantworten, Formatflags, Goldlabel, Vorhersage, Verifier-Ausgaben, Laufzeiten und Tokenzahlen. SQLite-Transaktionen erhalten bereits abgeschlossene Beispiele auch bei einem harten Prozessabbruch. Normale Unterbrechungen exportieren zusätzlich die bis dahin vorhandenen JSONL-Ergebnisse.

Die Dreiklassen-Pipeline und die Trainingskomponenten verwenden VitaminC. Die separate LLM-AggreFact-Dev-Stichprobe dient der Verifier-Auswahl. Die SFT-/DPO-Komponenten bleiben für spätere Experimente erhalten; ein Trainingsversuch mit der aktuellen reinen Pilotaufteilung wird vor dem Laden von Modellgewichten abgewiesen.

Weitere methodische Festlegungen: [docs/methodology.md](docs/methodology.md). Technischer Prüfstand: [docs/validation.md](docs/validation.md).
