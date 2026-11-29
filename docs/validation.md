# Technischer Prüfstand des VitaminC-Piloten

Stand: 29. November 2026. Dieser Bericht beschreibt Implementierungsprüfungen, keine empirischen Qualitätswerte der großen Modelle.

Die aktualisierte Testsuite umfasst 55 bestandene Tests. Statische Prüfung mit Ruff bestanden. Hauptumgebung: Python 3.12.9, PyTorch 2.15.0, Transformers 5.24.1 und PEFT 0.22.0; vollständige Versionsliste in `requirements-tested.txt`.

- Die offizielle VitaminC-Testdatei wurde heruntergeladen und gegen ihre festgelegte SHA-256-Prüfsumme verifiziert.
- Der neue Pilot wurde mit 1.000 realen Beispielen aufbereitet: 500 SUPPORTS, 299 REFUTES, 201 NOT ENOUGH INFO; 323 vollständige Kontrastfälle aus 256 Artikeln. Alle 1.000 Eingabepaare sind verschieden. Trainings-/Validierungsdateien und eine zusätzliche finale Testauswahl sind leer.
- Automatisierte Prüfungen decken die drei nativen Labels, striktes JSON ohne Reparatur, vollständige Schemaeinhaltung, getrennte Format-/Klassifikationsmetriken und fehlende Verifier-Scores ab.
- Die kompakte Prompt-Schnittstelle wird für alle sechs Verifier geprüft: ausschließlich finaler Score und konfigurierte Skala, keine Beschreibungen oder Zwischenwerte. Native Werte größer als 1, negative Cosinuswerte, echte Nullscores und fehlende Scores bleiben unterscheidbar. Die vollständigen Rohsignale werden nicht verändert; eine Änderung nur der Prompt-Skalen löst keine erneute Verifier-Berechnung aus.
- Ein Integrationstest prüft die Reihenfolge: erst sämtliche J0-Vorhersagen, dann sämtliche Signalberechnungen, anschließend sämtliche JE-Vorhersagen. Beide Bedingungen erhalten dieselben Eingaben. Dieser Test verwendet ausdrücklich kleine synthetische Fixtures.
- Ein weiterer Integrationstest unterbricht den ersten Judge-Lauf und setzt den gesamten Piloten ohne Wiederholung bereits abgeschlossener Beispiele fort.
- Gruppenstichprobe, Originalsplit-/Revisionstypfilter, Prüfsummen, Cache-Invalidierung und Schutz gegen Training auf Pilot-Testdaten werden geprüft.
- Die vorhandenen lokalen Modelltests führen weiterhin echtes SFT/DPO und deren Checkpoint-Wiederaufnahme mit sehr kleinen Zufallsmodellen aus. Zusätzlich wird die reale Qwen3.5-Architektur mit kleinem nativen Tokenizer und einem SFT-Schritt geprüft. Diese technischen Tests verwenden keine Pilotbeispiele zum Training.

Nicht ausgeführt: die beiden vollständigen wissenschaftlichen 1.000-Beispiele-Läufe mit dem großen Qwen3.5-4B-Checkpoint und sämtlichen Original-Verifiergewichten. Insbesondere benötigen AlignScore und QAFactEval weiterhin die dokumentierten separaten Umgebungen. Es werden keine Ergebnisse dieser großen Modelle aus den synthetischen Tests abgeleitet.

Die feste QAFactEval-Promptnormalisierung wird an Nullwerten, fehlenden Werten, Zwischenwerten und beiden Bereichsüberschreitungen geprüft. Ein Evaluationstest kontrolliert gleichzeitig den normierten Judge-Eingang, den unveränderten Rohscore in der Ergebnisdatei und die gespeicherten Transformationsmetadaten. Die Ausreißerstatistik nennt ihren Nenner; reine Promptnormalisierung invalidiert den Verifier-Cache nicht. Diese Prüfungen verwenden synthetische Werte und enthalten keine empirische QAFactEval-Scoreverteilung.
