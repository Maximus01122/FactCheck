import json
from pathlib import Path

import pytest

from factcheck.config import VerifierSpec, load_config
from factcheck.schema import Evidence, Signal
from factcheck.verifiers.base import cache_key, load_features, make_verifier, save_features, score_examples
from factcheck.verifiers.lynx import FIXED_QUESTION, Lynx, MODEL_ID


@pytest.fixture
def lynx_spec():
    return VerifierSpec.model_validate({
        "backend": "lynx",
        "models": {"model": {"id": MODEL_ID, "max_input_tokens": 7400, "max_new_tokens": 600}},
    })


@pytest.fixture
def generation(monkeypatch):
    state = {"text": '{"REASONING": ["Supported by document."], "SCORE": "PASS"}',
             "truncated": False, "messages": [], "closed": 0}

    class Runner:
        def __init__(self, spec):
            state["spec"] = spec

        def generate(self, messages):
            state["messages"].append(messages)
            return {"text": state["text"], "truncated": state["truncated"],
                    "input_tokens": 200, "output_tokens": 30, "generation_config": {}}

        def close(self):
            state["closed"] += 1

    monkeypatch.setattr("factcheck.verifiers.lynx.HFJudge", Runner)
    return state


@pytest.mark.parametrize("verdict,value,reasoning", [("PASS", 1.0, ["Supported."]),
                                                    ("FAIL", 0.0, "Unsupported.")])
def test_dispatch_whole_answer_verdict_and_prompt(project, example, lynx_spec, generation,
                                                verdict, value, reasoning):
    generation["text"] = json.dumps({"REASONING": reasoning, "SCORE": verdict})
    example = example.model_copy(update={
        "evidence": example.evidence + [Evidence(id="second", text="A second complete source.")],
        "metadata": {"hidden": "SECRET_METADATA"},
    })
    verifier = make_verifier(lynx_spec, project)
    assert isinstance(verifier, Lynx)
    signal = verifier.score(example, "lynx")
    assert (signal.status, signal.label, signal.score) == ("ok", verdict, value)
    assert len(signal.units) == 1
    assert signal.units[0].text == example.claim
    assert signal.units[0].evidence_ids == ["source", "second"]
    assert signal.provenance["reasoning"] == reasoning
    assert "not a probability" in signal.semantics
    messages = generation["messages"][0]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    prompt = messages[0]["content"]
    for text in (FIXED_QUESTION, example.claim, *(e.text for e in example.evidence)):
        assert text in prompt
    assert "SECRET_METADATA" not in prompt and "synthetic test fixture" not in prompt
    assert signal.summary["fixed_question"] == FIXED_QUESTION
    assert example.question not in prompt
    verifier.close()
    assert generation["closed"] == 1


@pytest.mark.parametrize("question", ["", "  ", "When did Ada arrive?"])
def test_fixed_question_ignores_dataset_question(project, example, lynx_spec, generation, question):
    lynx_spec.options["fixed_question"] = "Is this answer grounded?"
    verifier = Lynx(lynx_spec, project)
    signal = verifier.score(example.model_copy(update={"question": question}), "lynx")
    assert signal.summary["fixed_question"] == "Is this answer grounded?"
    assert "Is this answer grounded?" in generation["messages"][0][0]["content"]
    assert "When did Ada arrive?" not in generation["messages"][0][0]["content"]


@pytest.mark.parametrize("text,truncated", [
    ('{"REASONING": "x", "SCORE": "PASS"}', True),
    ('{"REASONING": "x", "SCORE": 0.8}', False),
    ('{"REASONING": "x", "SCORE": "UNKNOWN"}', False),
    ('{"REASONING": "x", "SCORE": "PASS", "SCORE": "FAIL"}', False),
    ('```json\n{"REASONING": "x", "SCORE": "PASS"}\n```', False),
    ('{"SCORE": "FAIL"}', False),
    ('{"REASONING": [1], "SCORE": "PASS"}', False),
    ('{"REASONING":', False),
])
def test_invalid_or_truncated_output_is_error_not_fail(project, example, lynx_spec, generation,
                                                     text, truncated):
    generation.update(text=text, truncated=truncated)
    signal = Lynx(lynx_spec, project).score(example, "lynx")
    assert signal.status == "error"
    assert signal.score is None and signal.label is None and not signal.units
    assert signal.provenance["generation"]["text"] == text


def test_context_budget_checked_before_loading(project, lynx_spec, generation):
    lynx_spec.models["model"].max_input_tokens = 7401
    with pytest.raises(ValueError, match="8000 tokens"):
        Lynx(lynx_spec, project)
    assert "spec" not in generation


def test_fixed_question_cache_ignores_dataset_question(example):
    lynx = {"spec": {"backend": "lynx"}}
    other = {"spec": {"backend": "minicheck"}}
    changed = example.model_copy(update={"question": "A different question?"})
    assert cache_key(example, lynx) == cache_key(changed, lynx)
    assert cache_key(example, other) == cache_key(changed, other)
    hidden = example.model_copy(update={"metadata": {"answer": "hidden"}})
    assert cache_key(example, lynx) == cache_key(hidden, lynx)


def test_scoring_cache_reuses_results_when_dataset_question_changes(project, example, lynx_spec, generation, monkeypatch):
    project.verifiers = {"lynx": lynx_spec}
    monkeypatch.setattr("factcheck.verifiers.base.signal_identity",
                        lambda *args: {"spec": {"backend": "lynx"}})
    lock = {"lynx.model": {"revision": "a" * 40}}
    score_examples(project, [example], lock, ["lynx"])
    score_examples(project, [example], lock, ["lynx"])
    assert len(generation["messages"]) == 1
    changed = example.model_copy(update={"question": "Different question?"})
    score_examples(project, [changed], lock, ["lynx"])
    assert len(generation["messages"]) == 1


def test_frozen_features_ignore_unused_dataset_question_including_subset_reads(project, example, monkeypatch):
    identities = {"lynx": {"spec": {"backend": "lynx"}},
                  "other": {"spec": {"backend": "similarity"}}}
    signals = {example.id: {name: Signal(name=name, status="ok", score=1.0, semantics="test")
                            for name in identities}}
    monkeypatch.setattr("factcheck.verifiers.base.signal_identity",
                        lambda config, lock, name, worker: identities[name])
    save_features(project, "development", [example], signals, identities)
    result, _ = load_features(project, "development", [example], {}, ["other"])
    assert result[example.id]["other"].score == 1.0
    changed = example.model_copy(update={"question": "Changed?"})
    result, _ = load_features(project, "development", [changed], {}, ["lynx"])
    assert result[example.id]["lynx"].score == 1.0


def test_bundled_configs_pin_lynx_and_include_it_in_panel():
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / "configs/models.lock.json").read_text())["lynx.model"]
    for name in ("base", "cluster"):
        config = load_config(root / "configs" / f"{name}.yaml")
        spec = config.verifiers["lynx"]
        assert spec.models["model"].id == lock["id"] == MODEL_ID
        assert spec.models["model"].revision == lock["revision"]
        assert len(lock["revision"]) == 40
        assert spec.models["model"].max_input_tokens + spec.models["model"].max_new_tokens == 8000
        assert "lynx" in config.conditions["M1"]
        assert spec.options["fixed_question"] == FIXED_QUESTION
        assert "not a probability" in config.prompt_signal_scales["lynx"]
    assert load_config(root / "configs/cluster.yaml").verifiers["lynx"].models["model"].device == "cuda"


@pytest.mark.models
def test_native_llama_generation_and_overflow_without_download(tmp_path, project, example):
    """Use random tiny Llama weights to exercise the real native generation path."""
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.set_num_threads(1)
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]",
                                       eos_token="[EOS]", unk_token="[UNK]")
    tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] }}{% endfor %}assistant:"
    path = tmp_path / "tiny_llama"
    tokenizer.save_pretrained(path)
    LlamaForCausalLM(LlamaConfig(vocab_size=3, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                max_position_embeddings=512, pad_token_id=0,
                                eos_token_id=1, bos_token_id=1)).save_pretrained(path)
    spec = VerifierSpec.model_validate({"backend": "lynx", "models": {"model": {
        "id": str(path), "device": "cpu", "dtype": "float32",
        "max_input_tokens": 500, "max_new_tokens": 2,
    }}})
    verifier = Lynx(spec, project)
    try:
        signal = verifier.score(example, "lynx")
        assert signal.status == "error"  # Random weights cannot emit a valid Lynx verdict.
        assert 0 < signal.provenance["generation"]["output_tokens"] <= 2
        assert type(verifier.runner.model).__name__ == "LlamaForCausalLM"
        verifier.model_spec.max_input_tokens = 1
        with pytest.raises(ValueError, match="No truncation performed"):
            verifier.score(example, "lynx")
    finally:
        verifier.close()


from factcheck.verifiers.lynx import parse_verdict

@pytest.mark.parametrize('raw,label,method', [
 ('{"REASONING": ["Supported"], "SCORE": "PASS"}', 'PASS', 'strict_json'),
 ('{"REASONING": [\'Supported\'], "SCORE": PASS}', 'PASS', 'terminal_score_field'),
 ('{"REASONING": [\'Not supported\'], "SCORE": FAIL}', 'FAIL', 'terminal_score_field'),
 ('{"REASONING": [\'Avan Jogia\'s career is described.\'], "SCORE": PASS}', 'PASS', 'terminal_score_field'),
])
def test_parse_explicit_verdict_format_variants(raw,label,method):
 verdict,used=parse_verdict(raw)
 assert verdict.SCORE==label and used==method

@pytest.mark.parametrize('raw', [
 '{"REASONING": "PASS and FAIL are mentioned"}',
 '{"REASONING": "x", "SCORE": "PASS", "SCORE": "FAIL"}',
 '{"REASONING": [\'x\'], "SCORE": PASS, "SCORE": FAIL}',
 '{"REASONING": [\'x\'], "SCORE": UNKNOWN}',
 '{"REASONING": [1], "SCORE": PASS}',
 '{"REASONING": [\'x\'], "EXTRA": [\'y\'], "SCORE": PASS}',
 '```json\n{"REASONING": [\'x\'], "SCORE": PASS}\n```',
 '{"REASONING": [\'x\'], "SCORE": PASS',
 'PASS',
])
def test_parse_rejects_ambiguous_or_malformed_verdict(raw):
 with pytest.raises(ValueError):parse_verdict(raw)

