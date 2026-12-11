import re
from types import SimpleNamespace

import pytest

from factcheck.config import VerifierSpec
from factcheck.schema import Evidence
from factcheck.verifiers.external import ExternalVerifier
from factcheck.verifiers.hf import MiniCheck


@pytest.fixture
def paper_example(example, monkeypatch):
    # Exercise the scoring logic without requiring NLTK data during unit tests.
    monkeypatch.setattr("nltk.tokenize.sent_tokenize", lambda text: re.findall(r"[^.]+\.", text.strip()))
    source = " ".join(" ".join([word] * 200) + "." for word in ("first", "second", "third"))
    return example.model_copy(update={
        "claim": "One. Two.",
        "sentences": ["Ignored annotation."],
        "evidence": [Evidence(id="source", text=source)],
    })


def test_paper_alignscore_splits_claim_and_uses_original_chunk_heuristic(project, paper_example, monkeypatch):
    requests = []

    class FixedWorker:
        identity = {}

        def __init__(self, spec, config):
            pass

        def request(self, payload):
            requests.append(payload)
            return [0.2, 0.8, 0.3, 0.4, 0.3, 0.6]

    monkeypatch.setattr("factcheck.verifiers.external.Worker", FixedWorker)
    spec = VerifierSpec(backend="alignscore", options={"scoring": "paper"})
    signal = ExternalVerifier(spec, project).score(paper_example, "alignscore")
    assert [claim.strip() for claim in requests[0]["claims"]] == ["One."] * 3 + ["Two."] * 3
    assert [len(context.split()) for context in requests[0]["contexts"]] == [200] * 6
    assert signal.score == pytest.approx((0.8 + 0.6) / 2)
    assert [unit.evidence_ids for unit in signal.units] == [["source"], ["source"]]


def test_paper_minicheck_scores_whole_claim_with_truncation(project, paper_example, monkeypatch):
    torch = pytest.importorskip("torch")
    requests = []

    class Tokenizer:
        eos_token = "</s>"

        def __call__(self, texts, **kwargs):
            requests.append((texts, kwargs))
            return {"input_ids": torch.zeros((len(texts), 2), dtype=torch.long)}

    class Model:
        device = "cpu"

        def __call__(self, **kwargs):
            logits = torch.zeros((2, 1, 210))
            logits[:, 0, 209] = torch.tensor([-1.0, 1.0])
            return SimpleNamespace(logits=logits)

    spec = VerifierSpec.model_validate({
        "backend": "minicheck",
        "options": {"scoring": "paper"},
        "models": {"model": {"id": "test/model", "max_input_tokens": 2048}},
    })
    verifier = MiniCheck(spec, project)
    monkeypatch.setattr(verifier, "load", lambda: None)
    verifier.model, verifier.tokenizer = Model(), Tokenizer()
    signal = verifier.score(paper_example, "minicheck")
    texts, kwargs = requests[0]
    assert [len(text.split("</s>")[0].removeprefix("predict: ").split()) for text in texts] == [400, 200]
    assert all(text.endswith("</s>One. Two.") for text in texts)
    assert kwargs["truncation"] is True and kwargs["max_length"] == 2048
    assert signal.score == pytest.approx(0.7310586)
