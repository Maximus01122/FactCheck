"""Download only the files used by each immutable Hugging Face checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from factcheck.config import load_config
from factcheck.io import file_hash, write_json
from factcheck.resources import resolve_models


def patterns(key, model_id=None):
    if key == "entities.model":
        return {"ignore_patterns": ["*.whl", "*.md", ".gitattributes"]}
    if key == "alignscore.backbone":
        return {"allow_patterns": ["config.json", "*tokenizer*", "vocab.json", "merges.txt"]}
    if key == "alignscore.model":
        return {"allow_patterns": ["AlignScore-large.ckpt"]}
    common = [
        "config.json",
        "generation_config.json",
        "*token*",
        "chat_template*",
        "spiece.model",
        "vocab.*",
        "merges.txt",
    ]
    legacy_minicheck = key == "minicheck.model" and model_id == "lytang/MiniCheck-Flan-T5-Large"
    if legacy_minicheck or key in {"refchecker.checker", "qafacteval.backbone"}:
        common += ["pytorch_model.bin"]
    else:
        common += ["*.safetensors", "*.safetensors.index.json"]
    if key == "minicheck.model" and not legacy_minicheck:
        # The pinned InternLM2 checkpoint includes custom architecture/tokenizer code.
        common += ["*.py", "*.model"]
    return {"allow_patterns": common}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--keys", nargs="+", help="Lock keys, for example refchecker.extractor")
    parser.add_argument("--filenames", nargs="+", help="Fetch selected files only; no complete-model receipt")
    parser.add_argument("--offline", action="store_true", help="Verify the local cache without network")
    args = parser.parse_args()
    config = load_config(args.config)
    lock = resolve_models(config)
    selected = args.keys or list(lock)
    if unknown := set(selected) - set(lock):
        parser.error(f"Unknown model keys: {sorted(unknown)}")
    output = config.path(config.artifacts_dir) / "model_receipts"
    for key in selected:
        entry = lock[key]
        print(f"Downloading/checking {key}: {entry['id']}@{entry['revision']}", flush=True)
        root = Path(
            snapshot_download(
                entry["id"],
                revision=entry["revision"],
                max_workers=2,
                local_files_only=args.offline,
                **({"allow_patterns": args.filenames} if args.filenames else patterns(key, entry["id"])),
            )
        )
        if args.filenames:
            print(
                f"Downloaded selected files for {key}; complete model validation still required", flush=True
            )
            continue
        if key in {"judge", "refchecker.extractor", "lynx.model"} or (
            key == "minicheck.model" and entry["id"] == "bespokelabs/Bespoke-MiniCheck-7B"
        ):
            indexes = list(root.glob("*.safetensors.index.json"))
            if len(indexes) != 1:
                raise ValueError(f"Expected one shard index for {key}")
            expected = set(json.loads(indexes[0].read_text())["weight_map"].values())
            if missing := [name for name in expected if not (root / name).is_file()]:
                raise ValueError(f"Missing shards for {key}: {missing}")
        files = {
            str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": file_hash(p)}
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        write_json(output / f"{key}.json", {"model": entry, "snapshot": str(root), "files": files})
        print(f"Verified {key}: {sum(f['bytes'] for f in files.values()) / 1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
