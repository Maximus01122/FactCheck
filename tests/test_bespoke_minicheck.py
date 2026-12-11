import importlib.util
import re
from pathlib import Path

import pytest

from factcheck.config import VerifierSpec, load_config
from factcheck.verifiers.base import make_verifier


def worker_module():
    path = Path(__file__).resolve().parents[1] / "workers/bespoke_minicheck.py"
    spec = importlib.util.spec_from_file_location("bespoke_test_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_yes_score_uses_full_vocabulary_and_sums_case_variants():
    torch = pytest.importorskip("torch")
    module = worker_module()
    tokens = ["No", "Yes", "yes", "Other", "YES", " Yes", "else", "another", "last"]

    class Tokenizer:
        def decode(self, ids):
            return tokens[ids[0]]

    logits = torch.tensor([[2.0, 1.0, 0.9, 0.8, 0.7, -1.0, -2.0]])
    result = module.yes_probability(logits, Tokenizer())[0]
    expected = logits.softmax(-1)[0, [1, 2, 4]].sum().item()
    assert result == pytest.approx(expected)
    assert result != pytest.approx(logits[:, [0, 1]].softmax(-1)[0, 1].item())
    # Match the author's top-five output: Yes outside that set contributes zero.
    outside = torch.tensor([[9.0, 0.0, -1.0, 8.0, -2.0, 7.0, 6.0, 5.0, 4.0]])
    assert module.yes_probability(outside, Tokenizer()) == [0.0]


def test_bespoke_dispatch_and_sentence_aggregation_preserve_evidence(project, example, monkeypatch):
    requests = []

    class Worker:
        identity = {"fixture": "bespoke"}

        def __init__(self, spec, config):
            pass

        def request(self, payload):
            requests.append(payload)
            if payload["op"] == "seed":
                return {}
            return {
                "contexts": [
                    {"id": "one.c0", "evidence_id": "one", "text": "First source."},
                    {"id": "two.c0", "evidence_id": "two", "text": "Second source."},
                ],
                "scores": [0.9, 0.2, 0.3, 0.5],
                "max_prompt_tokens": 90,
            }

        def close(self):
            requests.append({"op": "close"})

    monkeypatch.setattr("factcheck.verifiers.minicheck.Worker", Worker)
    monkeypatch.setattr("nltk.tokenize.sent_tokenize", lambda text: re.findall(r"[^.]+\.", text.strip()))
    spec = VerifierSpec.model_validate(
        {
            "backend": "minicheck",
            "models": {"model": {"id": "bespokelabs/Bespoke-MiniCheck-7B"}},
            "options": {"scoring": "paper", "threshold": 0.5},
        }
    )
    verifier = make_verifier(spec, project)
    verifier.set_seed(42)
    signal = verifier.score(example.model_copy(update={"claim": "First. Second."}), "minicheck")
    assert verifier.identity == {"fixture": "bespoke"}
    assert requests[0] == {"op": "seed", "seed": 42}
    assert [claim.strip() for claim in requests[1]["claims"]] == ["First.", "Second."]
    assert requests[1]["evidence"] == [{"id": "source", "text": example.evidence[0].text}]
    assert signal.score == 0.5  # Minimum of per-sentence maxima (0.9, 0.5), not their mean.
    assert [u.label for u in signal.units] == ["supported", "unsupported"]
    assert [u.evidence_ids for u in signal.units] == [["one"], ["two"]]
    assert signal.summary["aggregation"] == "minimum"
    assert "insufficient information" in signal.semantics
    verifier.close()
    assert requests[-1] == {"op": "close"}


class WordTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return " ".join(message["content"] for message in messages) + " assistant:"

    def encode(self, text, **kwargs):
        return list(range(len(text.split())))


def chunker(monkeypatch, limit):
    monkeypatch.setattr("nltk.tokenize.sent_tokenize", lambda text: re.findall(r"[^.]+\.", text.strip()))
    module = worker_module()
    worker = module.BespokeMiniCheck.__new__(module.BespokeMiniCheck)
    worker.ms = {"max_input_tokens": limit}
    worker.tokenizer = WordTokenizer()
    return worker


def test_chunking_preserves_all_sentences_and_source_ids_with_exact_prompt_budget(monkeypatch):
    worker = chunker(monkeypatch, 1000)
    claims = ["One.", "This claim needs more prompt tokens."]
    worker.ms["max_input_tokens"] = worker.prompt_size("First source sentence.", claims)
    contexts = worker.contexts(
        [
            {"id": "a", "text": "First source sentence. Second source sentence.\nThird source sentence."},
            {"id": "b", "text": "Other source sentence."},
        ],
        claims,
    )
    assert [c["text"].strip() for c in contexts] == [
        "First source sentence.",
        "Second source sentence.",
        "Third source sentence.",
        "Other source sentence.",
    ]
    assert [c["evidence_id"] for c in contexts] == ["a", "a", "a", "b"]
    assert all(worker.prompt_size(c["text"], claims) <= worker.ms["max_input_tokens"] for c in contexts)


def test_oversized_claim_or_single_source_sentence_fails_without_truncation(monkeypatch):
    worker = chunker(monkeypatch, 1000)
    worker.ms["max_input_tokens"] = worker.prompt_size("", ["One."])
    with pytest.raises(ValueError, match="source sentence exceeds token limit"):
        worker.contexts([{"id": "source", "text": "Too many source words."}], ["One."])
    with pytest.raises(ValueError, match="claim and chat prompt exceed"):
        worker.contexts([{"id": "source", "text": "Short."}], ["Too many claim words."])


def test_bespoke_model_and_worker_are_pinned_in_all_bundled_configs():
    root = Path(__file__).resolve().parents[1]
    import json

    lock = json.loads((root / "configs/models.lock.json").read_text())["minicheck.model"]
    for name in ("base", "cluster"):
        config = load_config(root / "configs" / (name + ".yaml"))
        spec = config.verifiers["minicheck"]
        assert spec.models["model"].id == lock["id"] == "bespokelabs/Bespoke-MiniCheck-7B"
        assert spec.models["model"].revision == lock["revision"]
        assert len(lock["revision"]) == 40
        assert spec.models["model"].max_input_tokens == 32768
        assert spec.options["command"] == [".venvs/minicheck/bin/python", "workers/worker.py"]
