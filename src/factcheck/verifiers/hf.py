from __future__ import annotations

import ast
import re

from ..models import HFJudge, release_memory, torch_options
from ..resources import download
from ..schema import Signal, UnitSignal
from .units import max_pair_units, minicheck_chunks, paper_contexts, score_summary, sentences, windows


class MiniCheck:
    def __init__(self, spec, config):
        self.spec = spec
        self.paper_scoring = spec.options.get("scoring") == "paper"
        self.semantics = (
            "MiniCheck-FT5 support score: whole claim against each source chunk, maximum over chunks."
            if self.paper_scoring
            else "MiniCheck-FT5 support score: best shared evidence window per supplied claim sentence."
        )
        self.model = self.tokenizer = None

    def load(self):
        if self.model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            ms = self.spec.models["model"]
            device, dtype = torch_options(ms)
            self.tokenizer = AutoTokenizer.from_pretrained(ms.id, revision=ms.revision)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(ms.id, revision=ms.revision, dtype=dtype).to(
                device
            )
            self.model.eval()

    def score(self, example, name):
        import torch

        self.load()
        if self.paper_scoring:
            claims = [example.claim]
            contexts = paper_contexts(example, minicheck_chunks, 500)
        else:
            claims = sentences(example)
            contexts = windows(
                example, self.spec.options.get("window_words", 120), self.spec.options.get("window_overlap", 30)
            )
        texts = [
            "predict: " + c["text"] + self.tokenizer.eos_token + claim for claim in claims for c in contexts
        ]
        scores = []
        batch_size = self.spec.options.get("batch_size", 8)
        limit = self.spec.models["model"].max_input_tokens
        tokenizer_options = {"truncation": True, "max_length": limit} if self.paper_scoring else {"truncation": False}
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[i : i + batch_size],
                padding=True,
                return_tensors="pt",
                **tokenizer_options,
            )
            if not self.paper_scoring and batch["input_ids"].shape[1] > limit:
                raise ValueError("MiniCheck pair exceeds token budget; decrease common evidence windows")
            batch = {k: v.to(self.model.device) for k, v in batch.items()}
            decoder = torch.zeros((len(batch["input_ids"]), 1), dtype=torch.long, device=self.model.device)
            with torch.inference_mode():
                logits = self.model(**batch, decoder_input_ids=decoder).logits[:, 0, [3, 209]]
                if self.paper_scoring:
                    logits = logits.cpu()
                scores.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
        threshold = self.spec.options.get("threshold", 0.5)
        units = max_pair_units(claims, contexts, scores, threshold)
        if self.paper_scoring:
            units[0].label = "supported" if units[0].score > threshold else "unsupported"
        summary = score_summary(units, threshold)
        return Signal(
            name=name,
            status="ok",
            score=summary["mean"],
            units=units,
            summary=summary,
            semantics=self.semantics,
        )

    def close(self):
        self.model = self.tokenizer = None
        release_memory()


class Similarity:
    semantics = "Cosine similarity of mean-pooled all-MiniLM embeddings; max per sentence over shared evidence windows. Relevance cue, not support probability."

    def __init__(self, spec, config):
        self.spec = spec
        self.model = self.tokenizer = None

    def score(self, example, name):
        import torch
        import torch.nn.functional as F

        if self.model is None:
            from transformers import AutoModel, AutoTokenizer

            ms = self.spec.models["model"]
            device, dtype = torch_options(ms)
            self.tokenizer = AutoTokenizer.from_pretrained(ms.id, revision=ms.revision)
            self.model = AutoModel.from_pretrained(ms.id, revision=ms.revision, dtype=dtype).to(device).eval()
        claims = sentences(example)
        contexts = windows(
            example, self.spec.options.get("window_words", 120), self.spec.options.get("window_overlap", 30)
        )
        texts = claims + [x["text"] for x in contexts]
        embeddings = []
        batch_size = self.spec.options.get("batch_size", 16)
        for i in range(0, len(texts), batch_size):
            encoded = self.tokenizer(
                texts[i : i + batch_size], padding=True, truncation=False, return_tensors="pt"
            )
            if encoded["input_ids"].shape[1] > self.spec.models["model"].max_input_tokens:
                raise ValueError(
                    "Similarity input exceeds token budget; decrease windows or inspect long sentences"
                )
            encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state.float()
                mask = encoded["attention_mask"].unsqueeze(-1)
                embeddings.append(F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1), p=2, dim=1))
        emb = torch.cat(embeddings)
        values = (emb[: len(claims)] @ emb[len(claims) :].T).flatten().cpu().tolist()
        units = max_pair_units(claims, contexts, values)
        summary = score_summary(units)
        return Signal(
            name=name,
            status="ok",
            score=summary["mean"],
            units=units,
            summary=summary,
            semantics=self.semantics,
        )

    def close(self):
        self.model = self.tokenizer = None
        release_memory()


class Entities:
    semantics = "Normalized exact surface-form presence of claim named entities in the supplied source. Alias/coreference errors remain possible; presence does not verify relations."

    def __init__(self, spec, config):
        self.spec = spec
        self.nlp = None
        self.worker = None
        if spec.options.get("command"):
            from .external import Worker

            self.worker = Worker(spec, config)
            self.identity = self.worker.identity

    def score(self, example, name):
        if self.worker is not None:
            entities = self.worker.request({"op": "score", "text": example.claim})
        else:
            entities = self.local_entities(example.claim)
        if not entities:
            return Signal(
                name=name, status="missing", semantics=self.semantics, reason="No named entities found"
            )
        units = []
        seen = set()
        for ent in entities:
            key = (ent["text"].casefold(), ent["label"])
            if key in seen:
                continue
            seen.add(key)
            pat = re.compile(r"(?<!\w)" + re.escape(ent["text"]) + r"(?!\w)", re.I)
            matched = [e.id for e in example.evidence if pat.search(e.text)]
            units.append(
                UnitSignal(
                    id=f"entity_{len(units)}",
                    text=ent["text"],
                    kind="entity",
                    score=float(bool(matched)),
                    label="present" if matched else "absent",
                    evidence_ids=matched,
                    details={"entity_type": ent["label"], "start": ent["start"], "end": ent["end"]},
                )
            )
        fraction = sum(u.score for u in units) / len(units)
        return Signal(
            name=name,
            status="ok",
            score=fraction,
            units=units,
            summary={"entities": len(units), "absent": sum(u.score == 0 for u in units)},
            semantics=self.semantics,
        )

    def local_entities(self, text):
        if self.nlp is None:
            import spacy
            from huggingface_hub import snapshot_download

            ms = self.spec.models["model"]
            root = snapshot_download(ms.id, revision=ms.revision, ignore_patterns=["*.whl", "*.md"])
            self.nlp = spacy.load(root, disable=["parser", "lemmatizer", "attribute_ruler"])
        return [
            {"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char}
            for e in self.nlp(text).ents
        ]

    def close(self):
        if self.worker is not None:
            self.worker.close()
        self.nlp = None
        release_memory()


def parse_triplets(text: str):
    triples = []
    for line in text.splitlines():
        match = re.search(r"\(.*\)", line)
        if not match:
            continue
        try:
            value = ast.literal_eval(match.group())
        except (SyntaxError, ValueError):
            continue
        if (
            isinstance(value, tuple)
            and len(value) == 3
            and all(isinstance(t, str) and t for t in value)
            and value != ("subject", "predicate", "object")
            and value not in triples
        ):
            triples.append(value)
    return triples


class RefChecker:
    semantics = "RefChecker extracted claim triplets plus RoBERTa NLI. Score is the fraction of extracted triplets with entailment only; extraction may omit claims. Project aggregation preserves mixed evidence. Labels describe supplied evidence only."

    def __init__(self, spec, config):
        self.spec, self.config = spec, config
        self.extractor = self.nli = self.tokenizer = None

    def extraction_prompt(self, example):
        src = self.spec.options["prompt_source"]
        path = download(
            src["url"],
            self.config.path(self.config.artifacts_dir) / "sources" / "refchecker_prompts.py",
            src["sha256"],
        )
        # Read literal public prompt constants, never execute downloaded Python/model output.
        tree = ast.parse(path.read_text())
        prompts = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and isinstance(n.targets[0], ast.Name)
            and isinstance(n.value, ast.Constant)
            and isinstance(n.value.value, str)
        }
        if example.question:
            return prompts["LLM_TRIPLET_EXTRACTION_PROMPT_Q"].format(q=example.question, a=example.claim)
        return prompts["LLM_TRIPLET_EXTRACTION_PROMPT"].format(input_text=example.claim)

    def score(self, example, name):
        import torch

        if self.extractor is None:
            self.extractor = HFJudge(self.spec.models["extractor"])
        extraction = self.extractor.generate([{"role": "user", "content": self.extraction_prompt(example)}])
        if extraction.get("truncated"):
            return Signal(
                name=name,
                status="error",
                semantics=self.semantics,
                reason="Triplet extraction reached token limit; no partial coverage score used",
                summary={"extractor_response": extraction["text"]},
            )
        triples = parse_triplets(extraction["text"])
        if not triples:
            return Signal(
                name=name,
                status="missing",
                reason="No valid triplets extracted; coverage unknown",
                semantics=self.semantics,
                summary={"extractor_response": extraction["text"]},
            )
        if self.nli is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            ms = self.spec.models["checker"]
            device, dtype = torch_options(ms)
            self.tokenizer = AutoTokenizer.from_pretrained(ms.id, revision=ms.revision)
            self.nli = (
                AutoModelForSequenceClassification.from_pretrained(ms.id, revision=ms.revision, dtype=dtype)
                .to(device)
                .eval()
            )
        contexts = windows(
            example, self.spec.options.get("window_words", 120), self.spec.options.get("window_overlap", 30)
        )
        units = []
        labels = self.spec.options.get("label_order", ["entailment", "neutral", "contradiction"])
        for i, triple in enumerate(triples):
            text = " ".join(triple)
            matrix = []
            for c in contexts:
                tokens = self.tokenizer(c["text"], text, truncation=False, return_tensors="pt")
                if tokens["input_ids"].shape[1] > self.spec.models["checker"].max_input_tokens:
                    raise ValueError("RefChecker NLI pair too long; no truncation performed")
                tokens = {k: v.to(self.nli.device) for k, v in tokens.items()}
                with torch.inference_mode():
                    probs = self.nli(**tokens).logits.float().softmax(-1)[0].cpu().tolist()
                matrix.append(
                    {
                        "window_id": c["id"],
                        "evidence_id": c["evidence_id"],
                        "label": labels[max(range(3), key=probs.__getitem__)],
                        "scores": dict(zip(labels, probs)),
                    }
                )
            found = {m["label"] for m in matrix}
            label = (
                "mixed_evidence"
                if {"entailment", "contradiction"} <= found
                else "entailment"
                if "entailment" in found
                else "contradiction"
                if "contradiction" in found
                else "neutral"
            )
            units.append(
                UnitSignal(
                    id=f"triplet_{i}",
                    text=text,
                    kind="triplet",
                    label=label,
                    score=None,
                    evidence_ids=sorted({m["evidence_id"] for m in matrix if m["label"] != "neutral"}),
                    details={
                        "triplet": list(triple),
                        "window_results": matrix,
                        "positive_evidence_ids": sorted(
                            {m["evidence_id"] for m in matrix if m["label"] == "entailment"}
                        ),
                        "negative_evidence_ids": sorted(
                            {m["evidence_id"] for m in matrix if m["label"] == "contradiction"}
                        ),
                    },
                )
            )
        counts = {label: sum(x.label == label for x in units) for label in labels + ["mixed_evidence"]}
        return Signal(
            name=name,
            status="ok",
            score=counts["entailment"] / len(units),
            units=units,
            summary={
                "triplets": len(units),
                "counts": counts,
                "aggregation": "Entailment and contradiction anywhere yields mixed_evidence; separate neutral label.",
                "extractor_output_tokens": extraction["output_tokens"],
            },
            semantics=self.semantics,
        )

    def close(self):
        if self.extractor:
            self.extractor.close()
        self.extractor = self.nli = self.tokenizer = None
        release_memory()
