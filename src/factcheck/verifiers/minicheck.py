"""Bespoke MiniCheck adapter; InternLM2 runs outside the Transformers 5 judge environment."""

from __future__ import annotations

from ..schema import Signal
from .external import Worker
from .units import max_pair_units, score_summary, sentences, windows


class BespokeMiniCheck:
    def __init__(self, spec, config):
        self.spec = spec
        self.paper_scoring = spec.options.get("scoring") == "paper"
        self.semantics = (
            "Bespoke-MiniCheck-7B: first-token Yes probability mass among the top five tokens; "
            "best source chunk per claim sentence, "
            + ("minimum across sentences. " if self.paper_scoring else "mean across sentences. ")
            + "Not calibrated; low support does not distinguish contradiction from insufficient information."
        )
        self.worker = Worker(spec, config)
        self.identity = self.worker.identity

    def set_seed(self, seed):
        self.worker.request({"op": "seed", "seed": seed})

    def score(self, example, name):
        if self.paper_scoring:
            from nltk.tokenize import sent_tokenize

            claims = sent_tokenize(example.claim) or [example.claim]
            payload = {"evidence": [{"id": e.id, "text": e.text} for e in example.evidence]}
        else:
            claims = sentences(example)
            payload = {
                "contexts": windows(
                    example,
                    self.spec.options.get("window_words", 120),
                    self.spec.options.get("window_overlap", 30),
                )
            }
        result = self.worker.request({"op": "score", "claims": claims, **payload})
        threshold = self.spec.options.get("threshold", 0.5)
        units = max_pair_units(claims, result["contexts"], result["scores"], threshold)
        for unit in units:
            unit.label = "supported" if unit.score > threshold else "unsupported"
        summary = score_summary(units, threshold)
        summary.update(
            aggregation="minimum" if self.paper_scoring else "mean",
            source_chunks=len(result["contexts"]),
            max_prompt_tokens=result["max_prompt_tokens"],
            native_score="first_token_yes_top5",
        )
        return Signal(
            name=name,
            status="ok",
            score=summary["minimum"] if self.paper_scoring else summary["mean"],
            units=units,
            summary=summary,
            semantics=self.semantics,
        )

    def close(self):
        self.worker.close()
