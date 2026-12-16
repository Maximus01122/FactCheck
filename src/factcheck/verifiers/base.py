from __future__ import annotations

import json
import time
from hashlib import sha256
from pathlib import Path

from ..io import digest, file_hash, read_jsonl, write_json, write_jsonl
from ..resources import resolved_spec
from ..runtime import Store, environment, seed_all
from ..schema import Signal
from .units import sentences


def configured_spec(config, lock, name):
    original = config.verifiers[name]
    return original.model_copy(
        update={"models": {role: resolved_spec(config, lock, f"{name}.{role}") for role in original.models}}
    )


def signal_identity(config, lock, name, worker_identity=None):
    spec = configured_spec(config, lock, name)
    root = Path(__file__).resolve().parents[1]
    sources = list((root / "verifiers").glob("*.py")) + [
        root / p for p in ("models.py", "schema.py", "io.py", "resources.py", "runtime.py")
    ]
    code = {str(p.relative_to(root)): file_hash(p) for p in sources}
    identity = {
        "spec": spec.model_dump(mode="json"),
        "seed": config.seed,
        "deterministic_algorithms": config.deterministic_algorithms,
        "code": code,
        "environment": environment(),
        "worker": worker_identity,
    }

    if spec.backend in {"alignscore", "minicheck"} and spec.options.get("scoring") == "paper":
        from nltk.data import find

        punkt = find("tokenizers/punkt_tab/english/")
        identity["sentence_tokenizer_data"] = {}
        for filename in ("abbrev_types.txt", "collocations.tab", "ortho_context.tab", "sent_starters.txt"):
            with punkt.join(filename).open() as stream:
                identity["sentence_tokenizer_data"][filename] = sha256(stream.read()).hexdigest()
    return identity


def cache_key(example, identity):
    return digest({"input": example.judge_input(), "sentences": sentences(example), "identity": identity})


def make_verifier(spec, config):
    from .hf import Entities, MiniCheck, RefChecker, Similarity

    if spec.backend in {"alignscore", "qafacteval"}:
        from .external import ExternalVerifier

        return ExternalVerifier(spec, config)
    if spec.backend == "minicheck" and spec.models["model"].id == "bespokelabs/Bespoke-MiniCheck-7B":
        from .minicheck import BespokeMiniCheck

        return BespokeMiniCheck(spec, config)
    if spec.backend == "lynx":
        from .lynx import Lynx

        return Lynx(spec, config)
    registry = {
        "minicheck": MiniCheck,
        "refchecker": RefChecker,
        "entities": Entities,
        "similarity": Similarity,
    }
    if spec.backend not in registry:
        raise ValueError(f"Unknown verifier backend: {spec.backend}")
    return registry[spec.backend](spec, config)


def score_examples(config, examples, lock, names):
    """Verifier-major execution frees each model before loading the next one."""
    seed_all(config.seed, config.deterministic_algorithms)
    cache = Store(config.path(config.cache_path))
    output = {e.id: {} for e in examples}
    identities = {}
    try:
        for name in names:
            spec = configured_spec(config, lock, name)
            if not spec.enabled:
                raise ValueError(f"Requested verifier is disabled: {name}")
            verifier = make_verifier(spec, config)
            try:
                identity = signal_identity(config, lock, name, getattr(verifier, "identity", None))
                identities[name] = identity
                raw_skip = getattr(config, "verifier_skip_datasets", None)
                if isinstance(raw_skip, dict):
                    skip_datasets = set(raw_skip.get(name, []))
                else:
                    skip_datasets = set()
                for i, example in enumerate(examples):
                    if example.dataset in skip_datasets:
                        if (i + 1) % 25 == 0:
                            print(f"{name}: {i + 1}/{len(examples)}", flush=True)
                        continue
                    key = cache_key(example, identity)
                    saved = cache.get(key)
                    if saved is not None and isinstance(saved, dict):
                        saved = dict(saved)
                        saved.pop("metadata", None)
                    if saved is None:
                        # Per-input seed makes resumed/partial computations reproducible.
                        input_seed = config.seed + int(key[:8], 16) % 1000000
                        seed_all(input_seed, config.deterministic_algorithms)
                        if hasattr(verifier, "set_seed"):
                            verifier.set_seed(input_seed)
                        start = time.monotonic()
                        try:
                            signal = verifier.score(example, name)
                        except Exception as exc:
                            signal = Signal(
                                name=name,
                                status="error",
                                semantics=verifier.semantics,
                                reason=f"{type(exc).__name__}: {exc}",
                            )
                        signal.elapsed_seconds = time.monotonic() - start
                        signal.provenance.update(cache_key=key, identity_sha256=digest(identity))
                        if signal.status != "error":
                            cache.put(key, signal.model_dump(mode="json"))
                        else:
                            write_json(
                                config.path(config.artifacts_dir) / "signal_errors" / f"{key}.json",
                                {
                                    "example_id": example.id,
                                    "signal": signal.model_dump(mode="json"),
                                    "identity": identity,
                                },
                            )
                    else:
                        signal = Signal.model_validate(saved)
                    output[example.id][name] = signal
                    if signal.status == "error" and not config.evaluation.get("allow_signal_errors", False):
                        raise RuntimeError(f"{name} failed on {example.id}: {signal.reason}")
                    if (i + 1) % 25 == 0:
                        print(f"{name}: {i + 1}/{len(examples)}", flush=True)
            finally:
                verifier.close()
    finally:
        cache.close()
    return output, identities


def save_features(config, split, examples, signals, identities):
    path = config.path(config.artifacts_dir) / "features" / f"{split}.jsonl"
    write_jsonl(
        path,
        [
            {
                "example_id": e.id,
                "input_hash": digest({"input": e.judge_input(), "sentences": sentences(e)}),
                "signals": {k: v.model_dump(mode="json") for k, v in signals[e.id].items()},
            }
            for e in examples
        ],
    )
    write_json(
        path.with_suffix(".manifest.json"),
        {"sha256": file_hash(path), "identities": identities, "example_ids": [e.id for e in examples]},
    )
    return path


def load_features(config, split, examples, lock, names, path_override=None):
    if not names:
        return {e.id: {} for e in examples}, {}
    path = (
        config.path(path_override)
        if path_override
        else config.path(config.artifacts_dir) / "features" / f"{split}.jsonl"
    )
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if manifest["sha256"] != file_hash(path):
        raise ValueError("Feature file checksum changed; run score again")
    for name in names:
        saved = manifest["identities"][name]
        current = signal_identity(config, lock, name, saved.get("worker"))
        # Worker receipts are verified during score. Evaluation needs no legacy worker process.
        if digest(current) != digest(saved):
            raise ValueError(
                f"Stale {name} features: configuration/code/environment changed; run score again"
            )
    rows = {r["example_id"]: r for r in read_jsonl(path)}
    result = {}
    for e in examples:
        r = rows[e.id]
        if r["input_hash"] != digest({"input": e.judge_input(), "sentences": sentences(e)}):
            raise ValueError(f"Stale feature input: {e.id}")
        result[e.id] = {n: Signal.model_validate(r["signals"][n]) for n in names}
    return result, {n: manifest["identities"][n] for n in names}
