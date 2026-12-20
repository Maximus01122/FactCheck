"""Judge backend that talks to a vLLM OpenAI-compatible server (see scripts/vllm_serve.sh).

Standard library only, so it works from the main venv: the vLLM server runs in its own venv with its own
torch, and the evaluation environment (and with it the verifier feature identities) stays untouched.
Requests are sent concurrently; the server's continuous batching and prefix caching do the speed-up.
"""

from __future__ import annotations

import copy
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .config import InferenceSpec, ModelSpec


class ServerError(RuntimeError):
    """The server rejected or failed a request (e.g. input longer than the served max_model_len)."""


def guided_schema(schema: dict, explanation_max_chars: int | None) -> dict:
    schema = copy.deepcopy(schema)
    if explanation_max_chars:
        for option in schema.get("properties", {}).get("explanation", {}).get("anyOf", []):
            if option.get("type") == "string":
                option["maxLength"] = explanation_max_chars
    return schema


class VLLMJudge:
    def __init__(self, spec: ModelSpec, inference: InferenceSpec, response_schema: dict | None = None):
        self.spec = spec
        self.inference = inference
        self.model = inference.served_model_name or (spec.adapter and "judge") or spec.id
        self.schema = None
        if inference.guided_json:
            if not response_schema:
                raise ValueError("guided_json needs the judgment JSON schema")
            self.schema = guided_schema(response_schema, inference.explanation_max_chars)
        self.url = inference.base_url.rstrip("/") + "/chat/completions"

    # ------------------------------------------------------------------ requests

    def _body(self, messages, n=1, temperature=None, top_p=None, seed=None, max_tokens=None):
        sample = self.spec.do_sample if temperature is None else temperature > 0
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.spec.max_new_tokens,
            "n": n,
            "temperature": (temperature if temperature is not None else self.spec.temperature) if sample else 0.0,
            "chat_template_kwargs": {"enable_thinking": self.spec.enable_thinking},
        }
        if sample:
            body["top_p"] = top_p if top_p is not None else self.spec.top_p
        if seed is not None:
            body["seed"] = seed
        if self.schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "judgment", "schema": self.schema, "strict": True},
            }
        return body

    def _post(self, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.inference.api_key:
            headers["Authorization"] = f"Bearer {self.inference.api_key}"
        data = json.dumps(body).encode()
        last = None
        for attempt in range(self.inference.retries + 1):
            request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.inference.request_timeout_seconds) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:500]
                if exc.code < 500:  # a rejected input will not get better on retry
                    raise ServerError(f"HTTP {exc.code}: {detail}") from None
                last = ServerError(f"HTTP {exc.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = ServerError(f"{type(exc).__name__}: {exc}")
            time.sleep(min(2.0 * (attempt + 1), 10.0))
        raise last

    def _result(self, response: dict, choice: dict, body: dict) -> dict:
        usage = response.get("usage") or {}
        return {
            "text": choice["message"].get("content") or "",
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens") if len(response["choices"]) == 1 else None,
            "truncated": choice.get("finish_reason") == "length",
            "generation_config": {
                k: v for k, v in body.items() if k not in ("messages", "response_format")
            }
            | {"backend": "vllm", "guided_json": self.schema is not None, "served_model": response.get("model")},
        }

    # ------------------------------------------------------------------ public API (same shape as HFJudge)

    def generate(self, messages) -> dict:
        body = self._body(messages)
        response = self._post(body)
        return self._result(response, response["choices"][0], body)

    def generate_many(self, batch) -> list:
        """One result dict per prompt, or the exception for a prompt the server could not serve."""

        def one(messages):
            try:
                return self.generate(messages)
            except Exception as exc:  # per-example failure must not abort the batch
                return exc

        with ThreadPoolExecutor(max_workers=self.inference.concurrency) as pool:
            return list(pool.map(one, batch))

    def sample_many(self, batch, n, temperature, top_p=None, seed=None, max_tokens=None) -> list:
        """n sampled completions per prompt: a list (per prompt) of result dicts, or the exception."""

        def one(item):
            index, messages = item
            body = self._body(messages, n, temperature, top_p, None if seed is None else seed + index, max_tokens)
            try:
                response = self._post(body)
                return [self._result(response, c, body) for c in response["choices"]]
            except Exception as exc:
                return exc

        with ThreadPoolExecutor(max_workers=self.inference.concurrency) as pool:
            return list(pool.map(one, enumerate(batch)))

    def close(self):
        pass
