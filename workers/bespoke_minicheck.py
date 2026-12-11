"""Pinned InternLM2 inference, imported only by the isolated MiniCheck worker."""

import re


# Author prompt: https://github.com/Liyan06/MiniCheck/blob/main/minicheck/utils.py
SYSTEM_PROMPT = (
    "Determine whether the provided claim is consistent with the corresponding document. "
    "Consistency in this context implies that all information presented in the claim is "
    "substantiated by the document. If not, it should be considered inconsistent. Please assess "
    'the claim\'s consistency with the document by responding with either "Yes" or "No".'
)


def yes_probability(logits, tokenizer):
    """Match the author implementation's first-token top-five Yes probability, not Yes/No softmax."""
    import torch

    logits = logits.float()
    values, indices = logits.topk(min(5, logits.shape[-1]), dim=-1)
    probabilities = (values - torch.logsumexp(logits, dim=-1, keepdim=True)).exp()
    return [
        sum(float(prob) for token, prob in zip(ids, probs) if tokenizer.decode([token]).lower() == "yes")
        for ids, probs in zip(indices.cpu().tolist(), probabilities.cpu().tolist())
    ]


class BespokeMiniCheck:
    def __init__(self, spec):
        from huggingface_hub import snapshot_download

        self.spec = spec
        self.ms = spec["models"]["model"]
        if self.ms["id"] != "bespokelabs/Bespoke-MiniCheck-7B":
            raise ValueError("The Bespoke worker requires bespokelabs/Bespoke-MiniCheck-7B")
        if not re.fullmatch(r"[0-9a-f]{40}", self.ms["revision"]):
            raise ValueError("Bespoke custom model code requires an immutable model revision")
        self.folder = snapshot_download(
            self.ms["id"],
            revision=self.ms["revision"],
            allow_patterns=["*.json", "*.model", "*.py", "*.safetensors"],
        )
        self.model = self.tokenizer = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self.ms["device"]
        if device == "auto":
            device = (
                "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            )
        dtype = self.ms["dtype"]
        if dtype == "auto":
            dtype = (
                "bfloat16"
                if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                else ("float16" if device.startswith(("cuda", "mps")) else "float32")
            )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.folder,
            trust_remote_code=True,
            local_files_only=True,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        kwargs = {
            "torch_dtype": getattr(torch, dtype),
            "trust_remote_code": True,
            "local_files_only": True,
            "attn_implementation": self.ms["attention_implementation"],
        }
        if self.ms.get("adapter"):
            raise ValueError("The Bespoke verifier does not support judge adapters")
        if self.ms.get("load_in_4bit"):
            raise ValueError(
                "Bespoke worker uses the pinned unquantized checkpoint; 4-bit loading is unsupported"
            )
        self.model = AutoModelForCausalLM.from_pretrained(self.folder, **kwargs).to(device).eval()

    def prompt(self, document, claim):
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": "Document: " + document + "\nClaim: " + claim},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def prompt_size(self, document, claims):
        return max(
            len(self.tokenizer.encode(self.prompt(document, claim), add_special_tokens=False))
            for claim in claims
        )

    def contexts(self, evidence, claims):
        from nltk.tokenize import sent_tokenize

        # Account for the actual chat prompt and every claim; never truncate either input.
        limit = self.ms["max_input_tokens"]
        if not 0 < limit <= 32768:
            raise ValueError("Bespoke max_input_tokens must be in 1..32768")
        if self.prompt_size("", claims) > limit:
            raise ValueError("MiniCheck claim and chat prompt exceed the configured token limit")
        contexts = []
        for item in evidence:
            chunks, current = [], []
            for line in item["text"].split("\n"):
                for sentence in [*sent_tokenize(line), "\n"]:
                    candidate = " ".join([*current, sentence]).replace(" \n ", "\n").strip()
                    if self.prompt_size(candidate, claims) > limit:
                        if current:
                            text = " ".join(current).replace(" \n ", "\n").strip()
                            if text:
                                chunks.append(text)
                            current = []
                        if self.prompt_size(sentence, claims) > limit:
                            raise ValueError(
                                "MiniCheck source sentence exceeds token limit; no truncation performed"
                            )
                    current.append(sentence)
            text = " ".join(current).replace(" \n ", "\n").strip()
            if text or not chunks:
                chunks.append(text)
            contexts.extend(
                {"id": item["id"] + ".c" + str(i), "evidence_id": item["id"], "text": text}
                for i, text in enumerate(chunks)
            )
        if not contexts:
            raise ValueError("Bespoke MiniCheck requires supplied evidence")
        return contexts

    def score(self, request):
        import torch

        self.load()
        claims = request["claims"]
        contexts = request.get("contexts")
        if contexts is None:
            contexts = self.contexts(request["evidence"], claims)
        if not claims or not contexts:
            raise ValueError("Bespoke MiniCheck requires nonempty claims and contexts")
        prompts = [self.prompt(context["text"], claim) for claim in claims for context in contexts]
        batch_size = int(self.spec["options"].get("batch_size", 1))
        if batch_size <= 0:
            raise ValueError("MiniCheck batch_size must be positive")
        scores, max_prompt_tokens = [], 0
        for start in range(0, len(prompts), batch_size):
            batch = self.tokenizer(
                prompts[start : start + batch_size],
                add_special_tokens=False,
                padding=True,
                truncation=False,
                return_tensors="pt",
            )
            length = batch["input_ids"].shape[1]
            if length > self.ms["max_input_tokens"]:
                raise ValueError("MiniCheck input exceeds token limit; no truncation performed")
            max_prompt_tokens = max(max_prompt_tokens, length)
            batch = {key: value.to(self.model.device) for key, value in batch.items()}
            positions = batch["attention_mask"].cumsum(-1) - 1
            positions.masked_fill_(batch["attention_mask"] == 0, 0)
            with torch.inference_mode():
                # Project only the last position, avoiding a sequence_length x 92,550 logits tensor.
                hidden = self.model.model(
                    **batch,
                    position_ids=positions,
                    use_cache=False,
                    return_dict=True,
                ).last_hidden_state[:, -1, :]
                logits = self.model.get_output_embeddings()(hidden)
                scores.extend(yes_probability(logits, self.tokenizer))
        return {"contexts": contexts, "scores": scores, "max_prompt_tokens": max_prompt_tokens}
