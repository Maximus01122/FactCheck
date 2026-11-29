from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from .io import file_hash, write_json


def download(url: str, destination: Path, sha256: str | None = None) -> Path:
    if destination.exists() and (sha256 is None or file_hash(destination) == sha256):
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".download")
    request = urllib.request.Request(url, headers={"User-Agent": "FactCheck-research/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=180) as src, temporary.open("wb") as dst:
            while chunk := src.read(1024 * 1024):
                dst.write(chunk)
        if sha256 and file_hash(temporary) != sha256:
            raise ValueError(f"Checksum mismatch: {url}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def model_specs(config):
    yield "judge", config.judge
    for name, spec in config.verifiers.items():
        if spec.enabled:
            for role, model in spec.models.items():
                yield f"{name}.{role}", model


def resolve_models(config, refresh: bool = False) -> dict:
    """Resolve branches to immutable HF SHAs once; subsequent runs reuse the lock."""
    from huggingface_hub import HfApi

    path = config.path(config.model_lock)
    lock = json.loads(path.read_text()) if path.exists() else {}
    changed = False
    api = None
    resolved = {}
    for key, spec in model_specs(config):
        local = Path(spec.id)
        if local.is_dir():
            entry = {
                "id": spec.id,
                "revision": "local",
                "files": {str(p.relative_to(local)): file_hash(p) for p in local.rglob("*") if p.is_file()},
            }
        elif (
            not refresh
            and (old := lock.get(key))
            and old["id"] == spec.id
            and (old.get("requested_revision") == spec.revision or old["revision"] == spec.revision)
        ):
            entry = old
        else:
            api = api or HfApi()
            info = api.model_info(spec.id, revision=spec.revision)
            entry = {"id": spec.id, "requested_revision": spec.revision, "revision": info.sha}
            if not re.fullmatch(r"[0-9a-f]{40}", info.sha or ""):
                raise ValueError(f"Could not resolve immutable revision for {spec.id}")
            lock[key] = entry
            changed = True
        resolved[key] = entry
    if changed:
        write_json(path, lock)
    return resolved


def resolved_spec(config, lock: dict, key: str):
    if key == "judge":
        spec = config.judge
    else:
        name, role = key.split(".", 1)
        spec = config.verifiers[name].models[role]
    return spec.model_copy(update={"revision": lock[key]["revision"]})
