"""Two existing development examples: prove small verifiers work on minor GPUs."""

import json

from factcheck.config import load_config
from factcheck.io import read_jsonl, write_json
from factcheck.resources import resolve_models
from factcheck.runtime import environment
from factcheck.schema import Example
from factcheck.verifiers.base import score_examples

config = load_config("configs/cluster_pilot_1024.yaml")
config.cache_path = "artifacts/cluster/minor_probe_signals.sqlite"
examples = [Example.model_validate(r) for r in read_jsonl(config.path("artifacts/readiness/examples.jsonl"))][
    :2
]
signals, identities = score_examples(
    config, examples, resolve_models(config), ["minicheck", "alignscore", "entities", "similarity"]
)
assert all(s.status == "ok" for values in signals.values() for s in values.values())
result = {
    "examples": len(examples),
    "environment": environment(),
    "identities": identities,
    "scores": {
        eid: {n: s.model_dump(mode="json") for n, s in values.items()} for eid, values in signals.items()
    },
}
write_json(config.path("artifacts/cluster/minor_pilot_probe.json"), result)
print(
    json.dumps({"examples": len(examples), "status": "passed", "torch": result["environment"]["torch"]}),
    flush=True,
)
