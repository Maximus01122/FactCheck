"""Patronus-Lynx verification using the model card's question/document/answer prompt."""

from __future__ import annotations

import ast
import re
from typing import Literal

from pydantic import ConfigDict

from ..models import HFJudge
from ..prompts import strict_json
from ..schema import Record, Signal, UnitSignal


MODEL_ID = "PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct"
CONTEXT_TOKENS = 8000
FIXED_QUESTION = "Is the answer faithful to the document?"

# https://huggingface.co/PatronusAI/Llama-3-Patronus-Lynx-8B-Instruct
PROMPT = '''Given the following QUESTION, DOCUMENT and ANSWER you must analyze the provided answer and determine whether it is faithful to the contents of the DOCUMENT. The ANSWER must not offer new information beyond the context provided in the DOCUMENT. The ANSWER also must not contradict information provided in the DOCUMENT. Output your final verdict by strictly following this format: "PASS" if the answer is faithful to the DOCUMENT and "FAIL" if the answer is not faithful to the DOCUMENT. Show your reasoning.

--
QUESTION (THIS DOES NOT COUNT AS BACKGROUND INFORMATION):
{question}

--
DOCUMENT:
{context}

--
ANSWER:
{answer}

--

Your output should be in JSON FORMAT with the keys "REASONING" and "SCORE":
{{"REASONING": <your reasoning as bullet points>, "SCORE": <your final score>}}
'''


class LynxVerdict(Record):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    REASONING: str | list[str]
    SCORE: Literal["PASS", "FAIL"]


PARSER_VERSION = "lynx-verdict-v2"


def parse_verdict(raw: str):
    """Keep strict JSON first; tolerate only an explicit final SCORE field.

    Lynx also emits Python-style reasoning lists and bare PASS/FAIL values.
    Never infer a verdict from the reasoning or accept multiple SCORE fields.
    """
    try:
        value = strict_json(raw)
    except ValueError:
        value = None
    else:
        return LynxVerdict.model_validate(value), "strict_json"
    if len(re.findall(r'''["']SCORE["']\s*:''', raw)) != 1:
        raise ValueError("Expected exactly one explicit SCORE field")
    match = re.fullmatch(
        r'''\s*\{\s*["']REASONING["']\s*:\s*(?P<reasoning>\[.*\]|".*"|'.*')\s*,\s*["']SCORE["']\s*:\s*(?P<score>"PASS"|"FAIL"|'PASS'|'FAIL'|PASS|FAIL)\s*\}\s*''',
        raw, re.DOTALL)
    if match is None:
        raise ValueError("No unambiguous terminal PASS/FAIL SCORE field")
    reasoning = match.group("reasoning").strip()
    try:
        parsed_reasoning = ast.literal_eval(reasoning)
    except (ValueError, SyntaxError):
        # Some reasoning strings contain unescaped apostrophes. Preserve that
        # block verbatim; do not pretend to have parsed individual bullet points.
        if not re.fullmatch(r'''\[\s*["'][^\[\]{}]*["']\s*\]''', reasoning, re.DOTALL):
            raise ValueError("Malformed reasoning container") from None
        parsed_reasoning = reasoning
    verdict = LynxVerdict.model_validate({
        "REASONING": parsed_reasoning, "SCORE": match.group("score").strip("\"'")})
    return verdict, "terminal_score_field"


class Lynx:
    semantics = (
        "Patronus-Lynx categorical grounding verdict on the whole answer against all supplied evidence: "
        "1=PASS, 0=FAIL. Binary label encoding, not a probability; FAIL does not distinguish "
        "contradiction from insufficient information. No input truncation or chunk aggregation."
    )

    def __init__(self, spec, config):
        self.spec = spec
        self.model_spec = spec.models["model"]
        if self.model_spec.max_input_tokens + self.model_spec.max_new_tokens > CONTEXT_TOKENS:
            raise ValueError("Lynx input plus output budget must not exceed 8000 tokens")
        self.question = self.spec.options.get("fixed_question", FIXED_QUESTION)
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("Lynx fixed_question must be a nonempty string")
        self.runner = None

    def score(self, example, name):
        messages = [{"role": "user", "content": PROMPT.format(
            question=self.question,
            context="\n\n".join(e.text for e in example.evidence),
            answer=example.claim,
        )}]
        if self.runner is None:
            self.runner = HFJudge(self.model_spec)
        generated = self.runner.generate(messages)
        provenance = {"generation": generated, "fixed_question": self.question,
                      "parser_version": PARSER_VERSION}
        try:
            if generated["truncated"]:
                raise ValueError("Lynx output reached max_new_tokens without EOS")
            verdict, parsing = parse_verdict(generated["text"])
            provenance["verdict_parsing"] = parsing
        except ValueError as exc:
            return Signal(name=name, status="error", semantics=self.semantics,
                          reason=f"Invalid Lynx verdict: {exc}", provenance=provenance)
        value = float(verdict.SCORE == "PASS")
        provenance["reasoning"] = verdict.REASONING
        return Signal(
            name=name, status="ok", score=value, label=verdict.SCORE,
            units=[UnitSignal(id="answer", text=example.claim, kind="answer", score=value,
                              label=verdict.SCORE, evidence_ids=[e.id for e in example.evidence])],
            summary={"verdict": verdict.SCORE, "unit_count": 1,
                     "input_tokens": generated["input_tokens"], "output_tokens": generated["output_tokens"],
                     "fixed_question": self.question},
            semantics=self.semantics, provenance=provenance,
        )

    def close(self):
        if self.runner is not None:
            self.runner.close()
            self.runner = None
