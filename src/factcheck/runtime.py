from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import random
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .io import canonical, digest, file_hash, write_json


def seed_all(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = deterministic
        torch.use_deterministic_algorithms(deterministic, warn_only=False)
    except ImportError:
        pass


def code_identity(root: Path) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL
            ).decode()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None

    paths = [
        p
        for base in [root / "src", root / "workers", root / "prompts", root / "configs", root / "scripts"]
        if base.exists()
        for p in base.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    paths += [
        root / name for name in ("pyproject.toml", "requirements-tested.txt") if (root / name).is_file()
    ]
    files = {str(p.relative_to(root)): file_hash(p) for p in sorted(paths)}
    status = git("status", "--porcelain")
    return {
        "git_commit": (git("rev-parse", "HEAD") or "").strip() or None,
        "git_status": status,
        "git_diff_sha256": digest(git("diff", "HEAD")),
        "source_files": files,
        "source_sha256": digest(files),
    }


def environment() -> dict:
    packages = {
        d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata.get("Name")
    }
    direct_urls = {}
    for d in importlib.metadata.distributions():
        url = d.read_text("direct_url.json")
        if url:
            direct_urls[d.metadata["Name"]] = json.loads(url)
    result = {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "direct_urls": direct_urls,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "import_bundle_sha256": os.environ.get("FACTCHECK_IMPORT_BUNDLE_SHA256"),
        "nondeterminism": [
            "Floating point kernels, accelerator type, threaded reductions and model/library versions can affect outputs.",
            "PYTHONHASHSEED must be set before Python starts; setting it at runtime has no effect.",
        ],
    }
    try:
        import torch

        result["torch"] = {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "mps": torch.backends.mps.is_available(),
            "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
    except ImportError:
        pass
    return result


class Store:
    """SQLite transactions avoid corrupt cache/results when an expensive run is interrupted."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=120)
        # WAL depends on shared memory and is unsuitable across NFS clients.
        # A rollback journal uses the filesystem's server-backed file locks.
        self.db.execute("PRAGMA journal_mode=DELETE")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS items (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")

    def get(self, key):
        row = self.db.execute("SELECT payload FROM items WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, value):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO items VALUES (?,?)", (key, canonical(value)))

    def values(self):
        return [json.loads(r[0]) for r in self.db.execute("SELECT payload FROM items ORDER BY key")]

    def close(self):
        self.db.close()


def create_run(config, kind: str, inputs: dict, models: dict, resume: str | None = None):
    code = code_identity(Path(config.project_root))
    env = environment()
    identity = digest(
        {
            "config": config.model_dump(mode="json"),
            "inputs": inputs,
            "models": models,
            "code": code["source_sha256"],
            "packages": env["packages"],
        }
    )
    if resume:
        path = config.path(resume)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["identity"] != identity:
            raise ValueError(
                "Resume rejected: configuration, inputs, code, model revision or environment changed"
            )
        return path
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = config.path(config.runs_dir) / f"{stamp}_{config.name}_{kind}_{identity[:8]}"
    path.mkdir(parents=True)
    write_json(
        path / "manifest.json",
        {
            "identity": identity,
            "kind": kind,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config": config.model_dump(mode="json"),
            "inputs": inputs,
            "models": models,
            "code": code,
            "environment": env,
        },
    )
    write_json(path / "resolved_config.json", config.model_dump(mode="json"))
    for relative in code["source_files"]:
        original = Path(config.project_root) / relative
        destination = path / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, destination)
    prompt = config.path(config.prompt)
    if prompt.is_file():
        shutil.copy2(prompt, path / "prompt_template.txt")
    dataset_manifest = config.path(config.artifacts_dir) / "data" / "dataset_manifest.json"
    if dataset_manifest.is_file():
        shutil.copy2(dataset_manifest, path / "dataset_manifest.json")
    pilot_manifest = dataset_manifest.parent / "pilot_manifest.json"
    if pilot_manifest.is_file():
        shutil.copy2(pilot_manifest, path / "pilot_manifest.json")
    if config.data.get("sample_manifest"):
        sample_manifest = config.path(config.data["sample_manifest"])
        if sample_manifest.is_file():
            shutil.copy2(sample_manifest, path / "sample_manifest.json")
    return path
