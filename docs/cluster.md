# Cluster-Einrichtung und zehn echte Funktionsprüfungs-Beispiele

Der Code wird mit Git übertragen. Modelle, virtuelle Umgebungen, Rohdaten, Cache und Ergebnisse werden nicht eingecheckt. Der Git-Checkout und alle großen Dateien sollen unter `/nfs/data8/fuchs/FactCheck` liegen. Zugangsdaten gehören weder in Git noch in Skripte oder Slurm-Logs.

Der Checkout ist dort eingerichtet. `/nfs/data8` ist der vom Clusterbetrieb empfohlene Speicher für Arbeitsdaten; das übergeordnete Benutzerverzeichnis `/nfs/data8/fuchs` ist nur für den Eigentümer zugänglich (Modus 0700). Anmeldung und Navigation:

```bash
ssh fuchs@madeira.dbs.ifi.lmu.de
cd /nfs/data8/fuchs/FactCheck
```

`configs/cluster.yaml` erbt alle wissenschaftlichen Festlegungen des Piloten. Qwen, MiniCheck, AlignScore, RefChecker und MiniLM verwenden CUDA. Der unveränderte große RefChecker-Extractor wird nicht quantisiert. Der alte QAFactEval-Stack läuft auf CPU in einer eigenen Python-3.8-Umgebung. Der spaCy-3.7-Checkpoint für Entity-Erkennung läuft in der passenden AlignScore-Umgebung statt im modernen Judge-Prozess.

## Git

Bei vorhandenem GitHub-Zugang kann direkt geklont werden. Ist der private GitHub-Zugang auf dem Cluster nicht eingerichtet, funktioniert ein Git-Bundle desselben Commits ohne Hinterlegen zusätzlicher Schlüssel:

```bash
# Lokal, nach dem Commit:
git bundle create /tmp/factcheck.bundle setup/cluster-readiness
scp /tmp/factcheck.bundle fuchs@madeira.dbs.ifi.lmu.de:/nfs/data8/fuchs/factcheck.bundle

# Auf dem Login-Knoten: ausschließlich Dateiverwaltung/Git und Slurm-Aufträge.
cd /nfs/data8/fuchs
git clone --branch setup/cluster-readiness factcheck.bundle FactCheck
cd FactCheck
git remote set-url origin git@github.com:Maximus01122/FactCheck.git
```

## Ausschließlich über Slurm ausführen

Alle bereitgestellten Slurm-Skripte verlangen `SLURM_JOB_ID`, damit sie nicht versehentlich auf dem Login-Knoten rechnen. Einrichtung erfolgt auf `minor`; Gesamtprüfung und Pilot auf `major` mit `--qos=major_student`. Dort höchstens ein eigener Auftrag gleichzeitig. Die Partition `all` wird nicht verwendet. Die Skriptvorlage hat zehn Minuten Laufzeit; größere Downloads, Gesamtprüfung und Pilot benötigen einen passenden `--time`-Wert.

```bash
sbatch --output=probe-%j.log scripts/cluster_probe.sh
sbatch --output=setup-main-%j.log scripts/cluster_setup.sh main
sbatch --output=setup-alignscore-%j.log scripts/cluster_setup.sh alignscore
sbatch --output=prepare-%j.log scripts/cluster_setup.sh prepare
sbatch --output=models-%j.log scripts/cluster_setup.sh models --keys similarity.model
```

Weitere Schlüssel: `judge`, `minicheck.model`, `alignscore.model`, `alignscore.backbone`, `qafacteval.backbone`, `refchecker.extractor`, `refchecker.checker`, `entities.model`. Download-Schritte bei einem Zeitlimit wiederholen; vorhandene vollständige Hugging-Face-Dateien werden wiederverwendet. `scripts/download_models.py` lädt nur benötigte Formate herunter und schreibt Prüfsummenbelege nach `artifacts/model_receipts/`. Einrichtungs-/Downloadaufträge können mit `--gres=none --qos=minor_student_prio` ohne GPU laufen. Abhängige Schritte erst nach erfolgreichem Abschluss ihrer Voraussetzungen starten.

Hauptumgebung: Python 3.12; AlignScore/Entities: Python 3.10; QAFactEval: Python 3.8. Fehlende vollständige Python-Runtimes werden mit einer projektlokalen Kopie von Micromamba unter `.runtimes/` eingerichtet, anschließend entstehen echte `venv`-Umgebungen. Die vom Cluster bereitgestellte Micromamba-Datei liegt zunächst nur auf dem Login-Knoten und muss als reine Dateikopie nach `.runtimes/bin/micromamba` übernommen werden; ausgeführt wird sie ausschließlich im Slurm-Auftrag. Keine Systeminstallation, kein `sudo`. Die tatsächlich installierten Pakete werden nach `artifacts/cluster/` eingefroren und in jedem Experimentlauf erneut protokolliert.

## QAFactEval

`scripts/setup_workers.py qafacteval --models` lädt standardmäßig nur die benötigten Originalartefakte: Fragengenerator, QA-Modell und LERC-QUIP. Die zwei alten LERC-Archive sind bei `use_lerc=False` ungenutzt und werden nicht benötigt. Optional: `--include-lerc`. Heruntergeladene Generierungsarchive werden im selben Dateisystem verlinkt statt doppelt kopiert.

`scripts/cluster_setup.sh qafacteval` erstellt `.venvs/qafacteval` mit dem ursprünglichen AllenNLP-/Transformers-Stack und einer CPU-Ausgabe von PyTorch 1.6. Die Hauptumgebung wird dadurch nicht verändert. `configs/cluster.yaml` startet diesen nativen Worker. Der Docker-Aufbau in `workers/Dockerfile.qafacteval` bleibt eine alternative lokale Ausführung; Docker und Apptainer werden auf dem Cluster nicht benötigt.

Der Fragengenerator verweist intern auf alte Downloadadressen. Der Adapter lädt denselben BART-Basischeckpoint aus der festgelegten Hugging-Face-Revision und übergibt ihn über die dafür vorgesehene AllenNLP-Archivschnittstelle. Trainierte QA-Artefakte bleiben unverändert. Bei AlignScore wird ein alter, nicht gelernter Positionspuffer auf exakte Gleichheit geprüft; alle gelernten Parameter werden weiterhin strikt geladen.

## Reale Funktionsprüfungen

Die zehn Fälle stammen ausschließlich aus VitaminC `dev.jsonl`, feste Revision und SHA-256 in `data/readiness_source.lock.json`. Die Auswahl verwendet Seed 20261129, zehn verschiedene Artikel, vier SUPPORTS, drei REFUTES und drei NOT ENOUGH INFO. Artikel und Eingabepaare des 1.000er-Piloten sind ausgeschlossen. Keine Schwellenoptimierung und keine wissenschaftlichen Qualitätsaussagen aus zehn Fällen.

```bash
# Nach vollständiger Einrichtung; nacheinander ausführen und Ergebnis prüfen:
sbatch --output=check-minicheck-%j.log scripts/cluster_readiness.sh minicheck
sbatch --output=check-alignscore-%j.log scripts/cluster_readiness.sh alignscore
sbatch --output=check-qafacteval-%j.log scripts/cluster_readiness.sh qafacteval
sbatch --output=check-refchecker-%j.log --partition=major --qos=major_student --gres=gpu:nvidia_rtx_a6000:1 scripts/cluster_readiness.sh refchecker
sbatch --output=check-entities-%j.log scripts/cluster_readiness.sh entities
sbatch --output=check-similarity-%j.log scripts/cluster_readiness.sh similarity
sbatch --output=check-assemble-%j.log scripts/cluster_readiness.sh assemble
```

Einzelberichte, Rohsignale und Stichprobenmanifest liegen in `artifacts/readiness/`. Fehlende fachliche Signale bleiben `null`; technische Fehler werden nicht als erfolgreiche Prüfung gewertet. Der abschließende Assemble-Schritt verlangt passende Prüfungen für alle sechs Komponenten und kontrolliert die kompakte Prompt-Projektion. Er startet noch keinen 1.000er-Piloten.

Die vollständige Prüfung umfasst J0, alle sechs Verifier, die kompakte Prompt-Übergabe und JE. Auf der bereits geprüften RTX A6000:

```bash
sbatch --gres=gpu:nvidia_rtx_a6000:1 --nodelist=worker-6 \
  --time=00:30:00 --output=readiness-all-%j.log scripts/cluster_all_checks.sh
```

Der RefChecker mit unverändertem Mistral-7B-Extractor wurde mit 24 GiB Arbeitsspeicher auf der 48-GB-GPU ausgeführt. Ein Auftrag mit 32 GiB kann auf diesem Knoten trotz freier GPU wegen anderweitig gebundenen Arbeitsspeichers warten. Auf anderen Knoten muss GPU-Speicher und CUDA-Kompatibilität zunächst geprüft werden.

`scripts/cluster_env.sh` legt große Modell-, Paket-, Laufzeit- und Bibliothekscaches unter dem Projekt ab. `scripts/stage_imports.sh` entpackt für jeden Auftrag das identische, per SHA-256 protokollierte Transformers-Wheel in ein temporäres lokales Verzeichnis. Das beschleunigt Importe auf dem NFS; isolierte Worker erhalten weiterhin ihre eigene Transformers-Version.

## Pilot starten

Nach bestandenen Verifier-Prüfungen und Sichtung beider Judge-Berichte kann der Pilot explizit gestartet werden. Er wurde im Rahmen der Einrichtung nicht gestartet. Die aktuelle Prüfung ergab 10/10 gültige Judge-Antworten für J0 und 9/10 für JE: Eine JE-Erklärung endet am Limit von 384 Ausgabetokens in einem unvollständigen JSON. Das strenge Gesamtskript meldet dies als Fehler; der wissenschaftliche Pilot kann solche Formatfehler erfassen und wertet sie als Fehler aus. Der Startschutz kontrolliert die bestandene Verifier-Prüfung in `report.json`. Es gibt keine automatische JSON-Reparatur oder Änderung der Generierungseinstellungen. Einzelheiten: [validation.md](validation.md).

Das Zeitlimit ist vor dem Start passend zu wählen; insbesondere QAFactEval läuft auf CPU.

```bash
sbatch --gres=gpu:nvidia_rtx_a6000:1 --nodelist=worker-6 \
  --time=1-00:00:00 --output=pilot-%j.log scripts/cluster_pilot.sh
```

Zur Wiederaufnahme desselben übergeordneten Pilotlaufordners:

```bash
sbatch --gres=gpu:nvidia_rtx_a6000:1 --nodelist=worker-6 \
  --time=1-00:00:00 --output=pilot-resume-%j.log \
  scripts/cluster_pilot.sh --resume-run runs/PILOT_RUN
```

Qwen verwendet funktionsfähige PyTorch-Referenzkernel. Die optionalen Beschleunigungspakete `causal_conv1d` und `flash-linear-attention` sind nicht installiert; Laufzeiten sind entsprechend nicht auf maximale Geschwindigkeit optimiert. Die Funktionsprüfung ist kein Nachweis eines vollständig durchgelaufenen 1.000er-Piloten oder eines großen SFT-/DPO-Trainings.
