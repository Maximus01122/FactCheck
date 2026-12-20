import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from factcheck.config import InferenceSpec, ModelSpec, VerifierSpec
from factcheck.evaluation import evaluate
from factcheck.io import read_jsonl
from factcheck.schema import Judgment
from factcheck.vllm_client import ServerError, VLLMJudge, guided_schema

GOOD = '{"label": "SUPPORTS", "explanation": null, "evidence_ids": []}'


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            text = body["messages"][-1]["content"]
            if "TOO_LONG" in text:
                code, payload = 400, {"error": {"message": "maximum context length exceeded"}}
            else:
                n = body.get("n", 1)
                finish = "length" if "CUT" in text else "stop"
                content = '{"label": "SUPPORTS", "explanat' if finish == "length" else GOOD
                payload = {
                    "model": body["model"],
                    "choices": [
                        {"message": {"content": content}, "finish_reason": finish} for _ in range(n)
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7 * n},
                }
                code = 200
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen
    httpd.shutdown()


def judge(url, **inference):
    return VLLMJudge(
        ModelSpec(id="org/model", max_new_tokens=64),
        InferenceSpec(backend="vllm", base_url=url, retries=0, **inference),
        Judgment.model_json_schema(),
    )


def msgs(text):
    return [{"role": "system", "content": "s"}, {"role": "user", "content": text}]


def test_generate_reports_tokens_and_greedy_request(server):
    url, seen = server
    out = judge(url).generate(msgs("hello"))
    assert out["text"] == GOOD and out["input_tokens"] == 11 and out["output_tokens"] == 7
    assert out["truncated"] is False
    body = seen[0]
    assert body["temperature"] == 0.0 and body["max_tokens"] == 64 and "top_p" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["model"] == "org/model" and "response_format" not in body


def test_truncation_and_server_errors_are_per_example(server):
    url, _ = server
    results = judge(url).generate_many([msgs("ok"), msgs("CUT"), msgs("TOO_LONG")])
    assert results[0]["truncated"] is False
    assert results[1]["truncated"] is True
    assert isinstance(results[2], ServerError) and "context length" in str(results[2])


def test_connection_failure_raises_server_error():
    with pytest.raises(ServerError):
        judge("http://127.0.0.1:9/v1").generate(msgs("x"))


def test_guided_json_sends_schema_with_bounded_explanation(server):
    url, seen = server
    judge(url, guided_json=True, explanation_max_chars=50).generate(msgs("hello"))
    rf = seen[0]["response_format"]["json_schema"]
    assert rf["strict"] is True
    options = rf["schema"]["properties"]["explanation"]["anyOf"]
    assert {"type": "string", "maxLength": 50} in options
    # the pydantic schema itself must stay untouched
    assert "maxLength" not in json.dumps(Judgment.model_json_schema())
    assert guided_schema(Judgment.model_json_schema(), None) == Judgment.model_json_schema()


def test_sample_many_returns_n_samples_with_distinct_seeds(server):
    url, seen = server
    out = judge(url).sample_many([msgs("a"), msgs("b")], n=4, temperature=0.7, top_p=0.9, seed=100)
    assert [len(x) for x in out] == [4, 4]
    assert sorted(b["seed"] for b in seen) == [100, 101]
    assert all(b["temperature"] == 0.7 and b["n"] == 4 for b in seen)


def test_evaluate_uses_batched_server_backend(project, monkeypatch, server):
    url, seen = server
    project.verifiers = {"qafacteval": VerifierSpec(backend="fixture")}
    project.conditions = {"M0": []}
    project.condition_prompts = {"M0": "prompts/m0.txt"}
    project.inference = InferenceSpec(backend="vllm", base_url=url, retries=0, concurrency=4)
    monkeypatch.setattr(
        "factcheck.evaluation.resolve_models",
        lambda c: {"judge": {"id": project.judge.id, "revision": project.judge.revision}},
    )
    run = evaluate(project, "development", ["M0"])
    rows = list(read_jsonl(run / "predictions.jsonl"))
    assert rows and all(r["status"] == "ok" for r in rows)
    assert all(r["metadata"]["inference_backend"] == "vllm" for r in rows)
    assert all(r["input_tokens"] == 11 for r in rows)
    assert len(seen) == len(rows)
