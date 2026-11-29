import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest


def test_pinned_generation_uses_supported_archive_api_and_restores_on_failure(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "workers/worker.py"
    spec = importlib.util.spec_from_file_location("qa_worker", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    calls = []

    class Predictor:
        @classmethod
        def from_path(cls, archive_path, predictor_name=None, cuda_device=-1,
                      dataset_reader_to_load="validation", frozen=True, import_plugins=True):
            return ("original", archive_path)

        @classmethod
        def from_archive(cls, archive, predictor_name=None,
                         dataset_reader_to_load="validation", frozen=True):
            return (archive, predictor_name, dataset_reader_to_load, frozen)

    def load_archive(archive_path, cuda_device=-1, overrides=""):
        calls.append((archive_path, cuda_device, json.loads(overrides)))
        return "trained_archive"

    predictors = ModuleType("allennlp.predictors")
    predictors.Predictor = Predictor
    archival = ModuleType("allennlp.models.archival")
    archival.load_archive = load_archive
    monkeypatch.setitem(sys.modules, "allennlp.predictors", predictors)
    monkeypatch.setitem(sys.modules, "allennlp.models.archival", archival)
    descriptor = Predictor.__dict__["from_path"]

    with pytest.raises(RuntimeError, match="constructor failed"):
        with worker.pinned_generation_archive("/pinned/bart", "/qa/generation.tar.gz"):
            result = Predictor.from_path(
                "/qa/generation.tar.gz", "question_generation", cuda_device=-1,
                import_plugins=False,
            )
            assert result == ("trained_archive", "question_generation", "validation", True)
            assert Predictor.from_path("/another/archive") == ("original", "/another/archive")
            raise RuntimeError("constructor failed")

    assert calls == [("/qa/generation.tar.gz", -1, {
        "model": {"model_name": "/pinned/bart"},
        "dataset_reader": {"model_name": "/pinned/bart"},
    })]
    assert Predictor.__dict__["from_path"] is descriptor
