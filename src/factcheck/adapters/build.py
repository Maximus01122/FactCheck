from __future__ import annotations

from pathlib import Path

from ..io import read_jsonl
from ..schema import Example
from ._util import ensure_unique_ids
from .halueval import load_halueval
from .ragtruth import load_ragtruth
from .scifact import load_scifact
from .vitaminc import load_vitaminc_jsonl
from .wice import load_wice


def load_canonical_jsonl(path: Path) -> list[Example]:
    return [Example.model_validate(row) for row in read_jsonl(path)]


def build_examples(source_specs: list[dict], project_root: Path) -> list[Example]:
    """Load and merge benchmark adapters from a list of source specifications."""
    all_examples: list[Example] = []
    for spec in source_specs:
        kind = spec["type"]
        if kind == "canonical":
            path = project_root / spec["path"]
            all_examples.extend(load_canonical_jsonl(path))
        elif kind == "vitaminc":
            path = project_root / spec["path"]
            all_examples.extend(load_vitaminc_jsonl(path))
        elif kind == "wice":
            root = project_root / spec["root"]
            all_examples.extend(
                load_wice(
                    root,
                    variant=spec.get("variant", "subclaim"),
                    splits=tuple(spec.get("splits", ("train", "dev", "test"))),
                )
            )
        elif kind == "ragtruth":
            root = project_root / spec["root"]
            all_examples.extend(
                load_ragtruth(
                    root,
                    task_types=tuple(spec.get("task_types", ("QA", "Summary"))),
                    quality=spec.get("quality", "good"),
                )
            )
        elif kind == "scifact":
            root = project_root / spec["root"]
            all_examples.extend(
                load_scifact(root, splits=tuple(spec.get("splits", ("train", "dev"))))
            )
        elif kind == "halueval":
            root = project_root / spec["root"]
            all_examples.extend(
                load_halueval(
                    root,
                    seed=int(spec.get("seed", 20261129)),
                    val_fraction=float(spec.get("val_fraction", 0.1)),
                    include_summarization=bool(spec.get("summarization", True)),
                )
            )
        else:
            raise ValueError(f"Unknown benchmark source type: {kind!r}")
    return ensure_unique_ids(all_examples)