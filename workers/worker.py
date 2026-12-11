"""Standalone worker: deliberately imports no packages from the modern judge environment."""

import contextlib
import hashlib
import importlib.metadata
import json
import random
import subprocess
import sys
import traceback
from pathlib import Path


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_hash(root):
    return {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
    }


def load_alignscore_state(model, state):
    import torch

    # Older Transformers serialized position_ids; newer RoBERTa rebuilds exactly
    # the same non-persistent buffer from its config. Never ignore trained parameters.
    name = "base_model.embeddings.position_ids"
    if name in state and name not in model.state_dict():
        expected = model.get_buffer(name)
        supplied = state[name]
        if supplied.shape != expected.shape or not torch.equal(supplied.cpu(), expected.cpu()):
            raise ValueError("AlignScore checkpoint has incompatible position_ids")
        state = {key: value for key, value in state.items() if key != name}
    model.load_state_dict(state, strict=True)


@contextlib.contextmanager
def pinned_generation_archive(backbone, generation_path):
    from allennlp.models.archival import load_archive
    from allennlp.predictors import Predictor

    descriptor = Predictor.__dict__["from_path"]
    original = Predictor.from_path

    def from_path(
        archive_path,
        predictor_name=None,
        cuda_device=-1,
        dataset_reader_to_load="validation",
        frozen=True,
        import_plugins=True,
    ):
        if Path(archive_path).resolve() != Path(generation_path).resolve():
            return original(
                archive_path, predictor_name, cuda_device, dataset_reader_to_load,
                frozen, import_plugins,
            )
        if import_plugins:
            from allennlp.common import plugins

            plugins.import_plugins()
        overrides = json.dumps({
            "model": {"model_name": backbone},
            "dataset_reader": {"model_name": backbone},
        })
        archive = load_archive(archive_path, cuda_device=cuda_device, overrides=overrides)
        return Predictor.from_archive(
            archive, predictor_name,
            dataset_reader_to_load=dataset_reader_to_load, frozen=frozen,
        )

    # AllenNLP 1.1 accepts overrides on load_archive, not Predictor.from_path.
    # Only substitute the pinned base-model URL for the unchanged trained archive.
    Predictor.from_path = staticmethod(from_path)
    try:
        yield
    finally:
        Predictor.from_path = descriptor


class Backend:
    def __init__(self, payload):
        self.spec = payload["spec"]
        self.options = self.spec["options"]
        self.root = Path(payload["project_root"])
        repo = None
        actual = None
        if self.options.get("repository_path"):
            repo = self.root / self.options["repository_path"]
            actual = subprocess.check_output(
                ["git", "-c", "safe.directory=" + str(repo), "-C", str(repo), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            if actual != self.options["repository_commit"]:
                raise ValueError("Worker repository is not at the configured immutable commit")
        self.identity = {
            "repository_commit": actual,
            "source_files": tree_hash(repo) if repo else {},
            "python": sys.version,
            "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        }
        if repo:
            sys.path.insert(0, str(repo / "src" if self.spec["backend"] == "alignscore" else repo))
        import numpy as np
        import torch

        random.seed(payload["seed"])
        np.random.seed(payload["seed"])
        torch.manual_seed(payload["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(payload["seed"])
        self.model = None
        if self.spec["backend"] == "entities":
            import spacy
            from huggingface_hub import snapshot_download

            ms = self.spec["models"]["model"]
            folder = snapshot_download(ms["id"], revision=ms["revision"], ignore_patterns=["*.whl", "*.md"])
            self.model = spacy.load(folder, disable=["parser", "lemmatizer", "attribute_ruler"])
            self.identity["weights"] = {"model_revision": ms["revision"], "files": tree_hash(Path(folder))}
        elif self.spec["backend"] == "minicheck":
            from bespoke_minicheck import BespokeMiniCheck

            self.minicheck = BespokeMiniCheck(self.spec)
            self.identity["weights"] = {
                "model_revision": self.minicheck.ms["revision"],
                "files": tree_hash(Path(self.minicheck.folder)),
            }
            self.identity["minicheck_worker_sha256"] = file_hash(Path(__file__).with_name("bespoke_minicheck.py"))
        elif self.spec["backend"] == "alignscore":
            from huggingface_hub import hf_hub_download, snapshot_download

            ms = self.spec["models"]["model"]
            self.ckpt = hf_hub_download(ms["id"], self.options["checkpoint_file"], revision=ms["revision"])
            backbone = self.spec["models"]["backbone"]
            self.backbone = snapshot_download(
                backbone["id"],
                revision=backbone["revision"],
                allow_patterns=["config.json", "*tokenizer*", "vocab.json", "merges.txt"],
            )
            self.identity["weights"] = {
                "checkpoint_sha256": file_hash(self.ckpt),
                "checkpoint_revision": ms["revision"],
                "backbone_revision": backbone["revision"],
            }
        else:
            self.folder = self.root / self.options["models_path"]
            receipt_path = self.folder / "receipt.json"
            receipt = json.loads(receipt_path.read_text())
            for relative, expected in receipt["files"].items():
                path = self.folder / relative
                if not path.is_file() or file_hash(path) != expected:
                    raise ValueError("QAFactEval artifact changed: " + relative)
            self.identity["weights"] = receipt
            if "backbone" in self.spec.get("models", {}):
                from huggingface_hub import snapshot_download

                ms = self.spec["models"]["backbone"]
                self.qa_backbone = snapshot_download(
                    ms["id"],
                    revision=ms["revision"],
                    allow_patterns=[
                        "config.json",
                        "*tokenizer*",
                        "vocab.json",
                        "merges.txt",
                        "pytorch_model.bin",
                    ],
                )
                self.identity["backbone"] = {"model": ms, "files": tree_hash(Path(self.qa_backbone))}
        self.identity["worker_sha256"] = file_hash(Path(__file__))

    def score(self, request):
        import torch

        if self.spec["backend"] == "entities":
            return [
                {"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
                for e in self.model(request["text"]).ents
            ]
        if self.spec["backend"] == "minicheck":
            return self.minicheck.score(request)
        if self.spec["backend"] == "alignscore":
            if self.model is None:
                from alignscore.model import BERTAlignModel
                from transformers import AutoTokenizer

                self.device = self.options.get("device", "cpu")
                if self.device == "auto":
                    self.device = "cuda" if torch.cuda.is_available() else "cpu"
                self.tokenizer = AutoTokenizer.from_pretrained(self.backbone, local_files_only=True)
                self.model = BERTAlignModel(model=self.backbone, using_pretrained=False)
                state = torch.load(self.ckpt, map_location="cpu", weights_only=False)
                load_alignscore_state(self.model, state["state_dict"])
                self.model.to(self.device).eval()
            scores = []
            batch_size = self.options.get("batch_size", 8)
            for start in range(0, len(request["claims"]), batch_size):
                contexts = request["contexts"][start : start + batch_size]
                claims = request["claims"][start : start + batch_size]
                limit = self.spec["models"]["model"]["max_input_tokens"]
                if self.options.get("scoring") == "paper":
                    # Original AlignScore preserves the claim first and retries with
                    # longest-first truncation if the claim itself cannot fit.
                    kwargs = {"padding": "max_length", "max_length": limit, "return_tensors": "pt"}
                    try:
                        encoded = self.tokenizer(contexts, claims, truncation="only_first", **kwargs)
                    except (ValueError, RuntimeError):
                        encoded = self.tokenizer(contexts, claims, truncation=True, **kwargs)
                else:
                    encoded = self.tokenizer(
                        contexts, claims, padding=True, truncation=False, return_tensors="pt"
                    )
                    if encoded["input_ids"].shape[1] > limit:
                        raise ValueError("AlignScore input exceeds token limit; no truncation performed")
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                with torch.no_grad():
                    # Official NLI head: index 0 is entailment. The public score(nli) wrapper
                    # selects a different head; use the underlying model explicitly.
                    logits = self.model(encoded).tri_label_logits
                    scores.extend(logits.float().softmax(-1)[:, 0].cpu().tolist())
            return scores
        if self.model is None:
            import qafacteval

            # QAEval uses -1 for CPU; the original QUIP scorer passes that integer to
            # torch.Module.to(), which requires 'cpu'. Keep the compatibility shim local.
            original = qafacteval.LERCQuipScorer

            def quip_cpu_compatible(**kwargs):
                if kwargs.get("cuda_device") == -1:
                    kwargs["cuda_device"] = "cpu"
                return original(**kwargs)

            qafacteval.LERCQuipScorer = quip_cpu_compatible
            folder = self.folder
            generation = str(folder / "generation/model.tar.gz")
            pinned = (
                pinned_generation_archive(self.qa_backbone, generation)
                if getattr(self, "qa_backbone", None) else contextlib.nullcontext()
            )
            try:
                with pinned:
                    self.model = qafacteval.QAFactEval(
                        lerc_quip_path=str(folder / "quip-512-mocha"),
                        generation_model_path=generation,
                        answering_model_dir=str(folder / "answering"),
                        lerc_model_path=str(folder / "lerc/model.tar.gz"),
                        lerc_pretrained_model_path=str(folder / "lerc/pretraining.tar.gz"),
                        cuda_device=self.options.get("cuda_device", -1),
                        use_lerc_quip=True,
                        verbose=False,
                        generation_batch_size=self.options.get("batch_size", 8),
                        answering_batch_size=self.options.get("batch_size", 8),
                        lerc_batch_size=4,
                    )
            finally:
                qafacteval.LERCQuipScorer = original
        output = self.model.score_batch_qafacteval(
            [request["document"]], [[request["response"]]], return_qa_pairs=True
        )[0]
        kept_questions = output[1][0] if output[1] else []
        return {
            "qa_count": len(kept_questions),
            "score": float(output[0]["qa-eval"]["lerc_quip"]) if kept_questions else None,
            "native_output": output,
        }


def main():
    backend = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            # Upstream libraries print progress. Keep stdout exclusively for the protocol.
            with contextlib.redirect_stdout(sys.stderr):
                if request["op"] == "init":
                    backend = Backend(request)
                    result = backend.identity
                elif request["op"] == "seed":
                    import numpy as np
                    import torch

                    random.seed(request["seed"])
                    np.random.seed(request["seed"])
                    torch.manual_seed(request["seed"])
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(request["seed"])
                    result = {}
                else:
                    result = backend.score(request)
            answer = {"result": result}
            encoded = json.dumps(answer, allow_nan=False, default=lambda x: x.item())
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            encoded = json.dumps({"error": type(e).__name__ + ": " + str(e)})
        print(encoded, flush=True)


if __name__ == "__main__":
    main()
