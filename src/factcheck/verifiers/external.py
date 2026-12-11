from __future__ import annotations

import json
import os
import subprocess

from ..schema import Signal
from .units import alignscore_chunks, max_pair_units, paper_contexts, score_summary, sentences, windows


class Worker:
    """Persistent JSON-lines worker. Its own package/weight receipt participates in caching."""

    def __init__(self, spec, config):
        self.spec, self.config = spec, config
        command = []
        for part in spec.options["command"]:
            part = part.replace("${FACTCHECK_PROJECT_ROOT}", config.project_root)
            command.append(str(config.path(part)) if part.startswith((".", "workers/")) else part)
        log_path = config.path(config.artifacts_dir) / "worker_logs" / f"{spec.backend}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log_path.open("a")
        worker_env = os.environ.copy()
        if worker_env.pop("FACTCHECK_IMPORT_DIR", None):
            # Legacy workers must use their own Transformers version.
            original_path = worker_env.pop("FACTCHECK_ORIGINAL_PYTHONPATH", "")
            if original_path:
                worker_env["PYTHONPATH"] = original_path
            else:
                worker_env.pop("PYTHONPATH", None)
            worker_env.pop("FACTCHECK_IMPORT_BUNDLE_SHA256", None)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            cwd=config.project_root,
            env=worker_env,
        )
        try:
            self.identity = self.request(
                {
                    "op": "init",
                    "spec": spec.model_dump(mode="json"),
                    "project_root": spec.options.get("worker_project_root", config.project_root).replace(
                        "${FACTCHECK_PROJECT_ROOT}", config.project_root
                    ),
                    "seed": config.seed,
                }
            )
        except Exception:
            self.close()
            raise

    def request(self, payload):
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker stopped; inspect {self.log.name}")
        try:
            result = json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Worker violated JSON protocol; inspect {self.log.name}") from e
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["result"]

    def close(self):
        if getattr(self, "process", None):
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            for stream in (self.process.stdin, self.process.stdout):
                stream.close()
        self.log.close()


class ExternalVerifier:
    def __init__(self, spec, config):
        self.spec = spec
        self.worker = Worker(spec, config)
        self.identity = self.worker.identity
        self.paper_scoring = spec.options.get("scoring") == "paper"
        if spec.backend == "alignscore":
            self.semantics = (
                "AlignScore NLI head: best source chunk per claim sentence, averaged across claim sentences."
                if self.paper_scoring
                else "AlignScore NLI head, shared sentence/evidence-window max pooling; not calibrated."
            )
        else:
            self.semantics = (
                "Official QAFactEval QA-only LERC/QUIP score on complete supplied evidence; "
                "native score scale, not a support probability."
            )

    def set_seed(self, seed):
        self.worker.request({"op": "seed", "seed": seed})

    def score(self, example, name):
        if self.spec.backend == "alignscore":
            if self.paper_scoring:
                from nltk.tokenize import sent_tokenize

                claims = sent_tokenize(example.claim) or [example.claim]
                contexts = paper_contexts(example, alignscore_chunks, 350)
            else:
                claims = sentences(example)
                contexts = windows(
                    example,
                    self.spec.options.get("window_words", 120),
                    self.spec.options.get("window_overlap", 30),
                )
            values = self.worker.request(
                {
                    "op": "score",
                    "contexts": [c["text"] for claim in claims for c in contexts],
                    "claims": [claim for claim in claims for c in contexts],
                }
            )
            threshold = self.spec.options.get("threshold", 0.5)
            units = max_pair_units(claims, contexts, values, threshold)
            summary = score_summary(units, threshold)
            return Signal(
                name=name,
                status="ok",
                score=summary["mean"],
                units=units,
                summary=summary,
                semantics=self.semantics,
            )
        result = self.worker.request(
            {
                "op": "score",
                "document": "\n\n".join(e.text for e in example.evidence),
                "response": example.claim,
            }
        )
        if result["qa_count"] == 0:
            return Signal(
                name=name,
                status="missing",
                semantics=self.semantics,
                reason="No questions survived the official consistency filter",
                summary={"qa_count": 0},
            )
        return Signal(
            name=name,
            status="ok",
            score=result["score"],
            semantics=self.semantics,
            summary={"qa_count": result["qa_count"], "native_score_key": "lerc_quip"},
            provenance={"native_output": result["native_output"]},
        )

    def close(self):
        self.worker.close()
