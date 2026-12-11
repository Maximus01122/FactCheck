from pathlib import Path

import pytest

from factcheck.config import Experiment, ModelSpec
from factcheck.data import prepare
from factcheck.io import write_jsonl
from factcheck.schema import Evidence, Example, Gold, Split


@pytest.fixture
def example():
    return Example(
        id="sample",
        dataset="synthetic",
        source_id="one",
        group_id="one",
        split=Split.DEVELOPMENT,
        question="When did Ada arrive?",
        claim="Ada arrived in 2020.",
        evidence=[Evidence(id="source", text="Ada arrived in 2020.")],
        gold=Gold(label="SUPPORTS", origin="synthetic test fixture"),
    )


@pytest.fixture
def project(tmp_path, example):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / "prompts").mkdir()
    for name in ("m0.txt", "m1.txt", "m2.txt"):
        (tmp_path / "prompts" / name).write_text((root / "prompts" / name).read_text())
    (tmp_path / "src").mkdir()
    (tmp_path / "src/version.py").write_text("VERSION=1\n")
    rows = []
    for split in Split:
        for i in range(2):
            identity = f"{split.value}_{i}"
            rows.append(
                example.model_copy(
                    update={
                        "id": identity,
                        "split": split,
                        "group_id": identity,
                        "source_id": identity,
                        "evidence": [
                            Evidence(id="source", text=f"{identity} Ada arrived in 2020. reftest{i}.")
                        ],
                    }
                )
            )
    write_jsonl(tmp_path / "canonical.jsonl", rows)
    config = Experiment(
        project_root=str(tmp_path),
        judge=ModelSpec(id="test/local", revision="a" * 40, device="cpu"),
        conditions={"M0": []},
        condition_prompts={"M0": "prompts/m0.txt"},
        data={"custom_jsonl": "canonical.jsonl"},
        bootstrap_samples=20,
    )
    prepare(config)
    return config