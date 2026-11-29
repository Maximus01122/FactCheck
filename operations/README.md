# CPU-Signale parallel zum unveränderten laufenden Piloten

Diese zusätzliche Ablaufsteuerung wurde am 30.11.2026 für den bereits laufenden 1.000er-Piloten ergänzt. `src/`, `workers/`, `prompts/`, `configs/`, `scripts/` und die Paketumgebungen bleiben unverändert, damit die ursprünglichen Laufidentitäten und J0-Checkpoints gültig bleiben. Die hier liegenden Dateien sind deshalb eine separat versionierte und gehashte Steuerungsschicht; sie werden nicht als Bestandteil des früher eingefrorenen Quellcodes ausgegeben.

`parallel_cpu.py` prüft die bestehende Laufidentität weiterhin mit dem originalen `create_run(..., resume=...)`, einschließlich Modellrevisionen, Konfiguration, Experimentquellcode und Bibliotheksversionen. Hinzu kommen unveränderte Datenprüfsummen und die exakt ausgewählten IDs. Nur die fachlich unnötige Forderung nach einem fertigen J0-Ergebnis ist in diesem separaten Eingang nicht enthalten. CPU-Signale erhalten ausschließlich die ursprünglichen Claim-/Source-Eingaben und verwenden unverändert `score_examples` und dessen originale Cache-Identitäten.

Das Array `cluster_cpu_parallel.sh` enthält neun CPU-Aufgaben mit höchstens vier gleichzeitig laufenden Aufgaben:

- Aufgabe 0: Entities für alle 1.000 Beispiele.
- Aufgaben 1–8: jeweils 125 Beispiele für QAFactEval, entsprechend den ursprünglichen acht Shards.

Ausgabeformat, Dateinamen und Cache-Dateien passen zu `pilot_parts.merge_pilot_parts`. Die zusätzlichen Produzentenbelege speichern auch die SHA-256-Werte dieser Startsteuerung. Der spätere ursprüngliche GPU-Auftrag kann die fertige Entity-Datei wiederverwenden; seine Abhängigkeit wird deshalb um CPU-Aufgabe 0 ergänzt. Die vier übrigen Komponenten werden wie vorgesehen nach J0 auf der A6000 berechnet. JE wartet auf den GPU-Auftrag und das gesamte neue CPU-Array.

`activate_parallel_cpu.py` verändert ausschließlich die noch wartenden Folgestufen. Es sichert die bestehende J0-SQLite-Datenbank mit der SQLite-Backup-API, protokolliert ihre bisherigen Datensätze und die originale Elternmanifest-Prüfsumme und prüft nach der Umschaltung, dass sämtliche bestehenden Zeilen unverändert erhalten sind. Der laufende J0-Auftrag ist gegen `hold`, `release`, `update` oder `scancel` durch diese Steuerung geschützt. Das bisherige wartende QA-Array wird erst ersetzt, nachdem die neuen Abhängigkeiten eingetragen sind. Bei einem Fehler bleibt ein vollständiges Aktionsprotokoll zur Wiederherstellung erhalten.

Für den aktuellen Lauf:

```bash
python3 operations/activate_parallel_cpu.py \
  --run-receipt artifacts/pilot_launch/20261129T223512Z/run.json \
  --j0-job 1092024 --gpu-job 1092025 \
  --old-cpu-array 1092026 --je-job 1092027
```

Dieser Befehl ist eine einmalige Umschaltung, kein zusätzlicher Modelllauf auf dem Login-Knoten. Alle Modellberechnungen erfolgen über Slurm. Er soll nach erfolgreicher Aktivierung nicht erneut mit den alten Job-IDs ausgeführt werden. Der konkrete Umstellungsbeleg und die Sicherung stehen im ursprünglichen Einreichungsordner unter `parallel_cpu_activation_*.json` beziehungsweise `J0_before_parallel_cpu_*.sqlite`.
