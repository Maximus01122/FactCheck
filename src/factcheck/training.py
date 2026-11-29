from __future__ import annotations

import json
from collections import defaultdict

from .data import load_examples, validate_splits
from .io import canonical, digest, file_hash, read_jsonl, write_json, write_jsonl
from .models import adapter_identity, chat_ids, load_causal, release_memory
from .prompts import prompt_messages, target_completion
from .resources import resolve_models, resolved_spec
from .runtime import create_run, seed_all
from .schema import Split
from .verifiers.base import load_features


def training_examples(config):
    parts = {s: load_examples(config, s) for s in ("train", "validation")}
    all_rows = sum(parts.values(), [])
    if any(e.split not in (Split.TRAIN, Split.VALIDATION) for e in all_rows):
        raise ValueError("Training accepts train/validation examples only")
    if not parts["train"] or not parts["validation"]:
        raise ValueError(
            "No training/validation data: the VitaminC test-origin pilot cannot be used for training"
        )
    # Verify against every held-out partition, even with a manually replaced training file.
    for s in ("development", "pilot_evaluation", "external_transfer", "test"):
        all_rows += load_examples(config, s)
    validate_splits(all_rows)
    return parts


def training_messages(config, parts, lock):
    condition = config.training.condition
    if condition not in config.conditions:
        raise ValueError(f"Unknown training condition: {condition}")
    template = config.path(config.prompt).read_text()
    names = config.conditions[condition]
    output, identities = {}, {}
    for split, examples in parts.items():
        features, identity = load_features(config, split, examples, lock, names)
        identities[split] = identity
        output[split] = {
            e.id: prompt_messages(
                template, e, features[e.id], config.prompt_signal_scales, config.prompt_score_normalization
            )
            for e in examples
        }
    return output, identities


def preference_pairs(config, examples, messages):
    """Use label-based preferences only; both completions must concern exactly one input/prompt."""
    if config.training.preference_strategy == "label_flip":
        result = []
        for e in examples:
            rejected = json.loads(target_completion(e))
            rejected["label"] = "REFUTES" if e.gold.label == "SUPPORTS" else "SUPPORTS"
            result.append(
                {
                    "example_id": e.id,
                    "chosen": target_completion(e),
                    "rejected": canonical(rejected),
                    "origin": "synthetic_label_flip",
                    "prompt_hash": digest(messages[e.id]),
                }
            )
        return result
    if config.training.preference_strategy != "from_predictions":
        raise ValueError("Unknown preference strategy")
    candidates = defaultdict(lambda: {"chosen": [], "rejected": []})
    expected = {e.id: e for e in examples}
    for filename in config.training.preference_predictions:
        for r in read_jsonl(config.path(filename)):
            if r["example_id"] not in expected or r["condition"] != config.training.condition:
                continue
            e = expected[r["example_id"]]
            if (
                r["split"] != e.split.value
                or r["input_hash"] != digest(e.judge_input())
                or r["prompt_hash"] != digest(messages[e.id])
                or r["gold"] != e.gold.model_dump(mode="json")
            ):
                raise ValueError(f"Preference source is not the same training input/prompt/reference: {e.id}")
            if r["status"] != "ok" or not r.get("prediction") or not r.get("raw_response"):
                continue
            side = "chosen" if r["prediction"]["label"] == e.gold.label else "rejected"
            candidates[e.id][side].append(r["raw_response"])
    result = []
    for e in examples:
        choices = candidates[e.id]
        if choices["chosen"] and choices["rejected"]:
            result.append(
                {
                    "example_id": e.id,
                    "chosen": sorted(set(choices["chosen"]))[0],
                    "rejected": sorted(set(choices["rejected"]))[0],
                    "origin": "same_prompt_sampled_label_preference",
                    "prompt_hash": digest(messages[e.id]),
                }
            )
    return result


def completion_tokens(tokenizer, messages, completion, spec, max_length):
    prompt = list(chat_ids(tokenizer, messages, spec))
    answer = tokenizer.encode(completion, add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("A completion EOS token is required")
    answer += [tokenizer.eos_token_id]
    ids = prompt + answer
    if len(ids) > max_length:
        raise ValueError(
            f"Training sequence has {len(ids)} tokens, limit {max_length}; no truncation performed"
        )
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prompt) + answer}


class CompletionCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        import torch

        width = max(len(f["input_ids"]) for f in features)
        return {
            key: torch.tensor([f[key] + [padding] * (width - len(f[key])) for f in features])
            for key, padding in [("input_ids", self.pad_id), ("attention_mask", 0), ("labels", -100)]
        }


class PreferenceCollator:
    def __init__(self, pad_id):
        self.base = CompletionCollator(pad_id)

    def __call__(self, features):
        import torch

        batch = self.base([f["chosen"] for f in features] + [f["rejected"] for f in features])
        batch["ref_chosen"] = torch.tensor([f["ref_chosen"] for f in features], dtype=torch.float32)
        batch["ref_rejected"] = torch.tensor([f["ref_rejected"] for f in features], dtype=torch.float32)
        return batch


def completion_logps(logits, labels):
    import torch.nn.functional as F

    shifted = labels[:, 1:]
    mask = shifted != -100
    safe = shifted.masked_fill(~mask, 0)
    # Cross entropy avoids allocating a second complete vocabulary-sized log-softmax tensor.
    losses = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), safe, reduction="none")
    return -(losses * mask).sum(-1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    import torch.nn.functional as F

    return -F.logsigmoid(beta * ((chosen - rejected) - (ref_chosen - ref_rejected))).mean()


def model_completion_logps(model, inputs, labels):
    """Project only positions predicting completion tokens when the model supports it.

    This avoids a full [batch, long evidence, vocabulary] float logits allocation.
    The complete evidence still participates in the model's hidden states/attention.
    """
    import inspect
    import torch
    import torch.nn.functional as F

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if "logits_to_keep" not in inspect.signature(base.forward).parameters:
        return completion_logps(model(**inputs, use_cache=False).logits, labels)
    positions = torch.where((labels[:, 1:] != -100).any(dim=0))[0]
    if not positions.numel():
        raise ValueError("No completion tokens available for the training loss")
    logits = model(**inputs, use_cache=False, logits_to_keep=positions).logits
    targets = labels[:, positions + 1]
    mask = targets != -100
    losses = F.cross_entropy(logits.float().transpose(1, 2), targets.masked_fill(~mask, 0), reduction="none")
    return -(losses * mask).sum(-1)


def sft_trainer_class():
    from transformers import Trainer

    class SFTTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs = dict(inputs)
            labels = inputs.pop("labels")
            values = model_completion_logps(model, inputs, labels)
            loss = -values.sum() / (labels[:, 1:] != -100).sum().clamp(min=1)
            return (loss, {"logits": values.detach().unsqueeze(-1)}) if return_outputs else loss

    return SFTTrainer


def dpo_trainer_class():
    from transformers import Trainer

    class DPOTrainer(Trainer):
        def __init__(self, *args, beta=0.1, **kwargs):
            self.beta = beta
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs = dict(inputs)
            rc, rr, labels = inputs.pop("ref_chosen"), inputs.pop("ref_rejected"), inputs.pop("labels")
            logps = model_completion_logps(model, inputs, labels)
            n = rc.shape[0]
            loss = dpo_loss(logps[:n], logps[n:], rc, rr, self.beta)
            return (
                (loss, {"logits": (logps[:n] - logps[n:]).detach().unsqueeze(-1)}) if return_outputs else loss
            )

    return DPOTrainer


def reference_logps(model, pairs, pad_id):
    import torch

    collator = CompletionCollator(pad_id)
    model.eval()
    output = []
    for pair in pairs:
        values = []
        for side in ("chosen", "rejected"):
            batch = {k: v.to(model.device) for k, v in collator([pair[side]]).items()}
            labels = batch.pop("labels")
            with torch.inference_mode():
                values.append(float(model_completion_logps(model, batch, labels)[0]))
        output.append(values)
    return output


def train(config, resume_run=None):
    from transformers import TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from datasets import Dataset

    t = config.training
    if t.method not in ("sft", "dpo") or t.overflow_policy not in ("error", "skip"):
        raise ValueError("Supported methods: sft/dpo; overflow_policy: error/skip")
    parts = training_examples(config)
    lock = resolve_models(config)
    messages, identities = training_messages(config, parts, lock)
    spec = resolved_spec(config, lock, "judge")
    if spec.adapter:
        spec = spec.model_copy(update={"adapter": str(config.path(spec.adapter))})
    if t.method == "dpo" and not spec.adapter:
        raise ValueError("DPO must start from an explicit SFT adapter; configure judge.adapter")
    lock = lock | {"initial_adapter_files": adapter_identity(spec.adapter)}
    inputs = {
        "data": {s: file_hash(config.path(config.artifacts_dir) / "data" / f"{s}.jsonl") for s in parts},
        "features": identities,
        "prompt": file_hash(config.path(config.prompt)),
        "preferences": {p: file_hash(config.path(p)) for p in t.preference_predictions},
    }
    run = create_run(config, t.method, inputs, lock, resume_run)
    print(f"Run: {run}", flush=True)
    seed_all(config.seed, config.deterministic_algorithms)
    # Prepare a quantized base before adding trainable LoRA parameters. Preparing an
    # already attached SFT adapter would freeze those parameters during DPO.
    base_spec = spec.model_copy(update={"adapter": None})
    model, tokenizer = load_causal(base_spec)
    trainer = None
    try:
        if t.lora:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if spec.load_in_4bit:
                model = prepare_model_for_kbit_training(
                    model, use_gradient_checkpointing=t.gradient_checkpointing
                )
            if spec.adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, spec.adapter, is_trainable=True)
            else:
                model = get_peft_model(
                    model,
                    LoraConfig(
                        task_type="CAUSAL_LM",
                        r=t.lora_r,
                        lora_alpha=t.lora_alpha,
                        lora_dropout=t.lora_dropout,
                        target_modules=t.lora_targets,
                    ),
                )
        elif spec.adapter:
            raise ValueError("An adapter requires training.lora: true")
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if t.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        tokenized, rejected, preference_records = {}, [], {}
        for split, examples in parts.items():
            rows = []
            pairs = preference_pairs(config, examples, messages[split]) if t.method == "dpo" else None
            preference_records[split] = pairs
            iterator = pairs if pairs is not None else examples
            for item in iterator:
                eid = item["example_id"] if isinstance(item, dict) else item.id
                try:
                    if t.method == "sft":
                        rows.append(
                            completion_tokens(
                                tokenizer, messages[split][eid], target_completion(item), spec, t.max_length
                            )
                        )
                    else:
                        row = {
                            side: completion_tokens(
                                tokenizer, messages[split][eid], item[side], spec, t.max_length
                            )
                            for side in ("chosen", "rejected")
                        }
                        rows.append(row)
                except ValueError as exc:
                    rejected.append({"id": eid, "split": split, "reason": str(exc)})
                    if t.overflow_policy == "error":
                        raise
            if not rows:
                raise ValueError(
                    f"No {t.method} training records in {split}. For DPO, collect correct/incorrect completions on the same training prompt."
                )
            tokenized[split] = rows
        write_jsonl(run / "excluded_training_examples.jsonl", rejected)
        if t.method == "dpo":
            write_json(run / "preference_pairs.json", preference_records)
            ref_path = run / "reference_logps.json"
            ref_key = digest({"initial_model": lock, "tokenized": tokenized})
            if ref_path.exists():
                reference = json.loads(ref_path.read_text())
                if reference["identity"] != ref_key:
                    raise ValueError("DPO reference cache does not match initial SFT model/pairs")
                if reference["values_sha256"] != digest(reference["values"]):
                    raise ValueError("DPO reference log probabilities changed")
            else:
                if resume_run:
                    raise ValueError(
                        "Cannot resume DPO without its original frozen-reference log probabilities"
                    )
                reference = {
                    "identity": ref_key,
                    "values": {
                        s: reference_logps(model, rows, tokenizer.pad_token_id)
                        for s, rows in tokenized.items()
                    },
                }
                reference["values_sha256"] = digest(reference["values"])
                write_json(ref_path, reference)
            for split, rows in tokenized.items():
                if len(rows) != len(reference["values"][split]):
                    raise ValueError("DPO reference count does not match preference pairs")
                for row, (rc, rr) in zip(rows, reference["values"][split]):
                    row.update(ref_chosen=rc, ref_rejected=rr)
        write_json(
            run / "training_data_summary.json",
            {
                "method": t.method,
                "condition": t.condition,
                "records": {s: len(rows) for s, rows in tokenized.items()},
                "excluded": len(rejected),
                "target": "Original three-way VitaminC labels; no invented numerical support fractions or human explanations.",
                "preference_strategy": t.preference_strategy if t.method == "dpo" else None,
            },
        )
        args = dict(
            output_dir=str(run / "checkpoints"),
            seed=config.seed,
            data_seed=config.seed,
            per_device_train_batch_size=t.per_device_train_batch_size,
            per_device_eval_batch_size=t.per_device_eval_batch_size,
            gradient_accumulation_steps=t.gradient_accumulation_steps,
            learning_rate=t.learning_rate,
            num_train_epochs=t.num_train_epochs,
            max_steps=t.max_steps,
            save_steps=t.save_steps,
            eval_steps=t.eval_steps,
            logging_steps=t.logging_steps,
            save_total_limit=t.save_total_limit,
            eval_strategy="steps",
            save_strategy="steps",
            report_to="none",
            remove_unused_columns=False,
            gradient_checkpointing=t.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            dataloader_num_workers=0,
            prediction_loss_only=True,
        )
        if t.method == "dpo":
            args["label_names"] = ["ref_chosen", "ref_rejected"]
        protected = {"output_dir", "seed", "data_seed", "remove_unused_columns", "label_names"}
        if protected & t.extra_arguments.keys():
            raise ValueError(
                f"Cannot override protected training arguments: {protected & t.extra_arguments.keys()}"
            )
        args.update(t.extra_arguments)
        cls = sft_trainer_class() if t.method == "sft" else dpo_trainer_class()
        kwargs = {} if t.method == "sft" else {"beta": t.beta}
        trainer = cls(
            model=model,
            args=TrainingArguments(**args),
            train_dataset=Dataset.from_list(tokenized["train"]),
            eval_dataset=Dataset.from_list(tokenized["validation"]),
            data_collator=(CompletionCollator if t.method == "sft" else PreferenceCollator)(
                tokenizer.pad_token_id
            ),
            processing_class=tokenizer,
            **kwargs,
        )
        checkpoint = (
            get_last_checkpoint(str(run / "checkpoints"))
            if resume_run
            else str(config.path(t.resume_from_checkpoint))
            if t.resume_from_checkpoint
            else None
        )
        if resume_run and not checkpoint:
            raise ValueError("No complete training checkpoint found in this run")
        result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(str(run / "final"))
        tokenizer.save_pretrained(run / "final")
        trainer.save_state()
        write_json(run / "training_metrics.json", result.metrics)
        write_json(
            run / "final" / "factcheck_training.json",
            {
                "run": str(run),
                "method": t.method,
                "condition": t.condition,
                "base": lock["judge"],
                "parent_adapter": spec.adapter,
                "inputs": inputs,
                "seed": config.seed,
            },
        )
    finally:
        del trainer, model
        release_memory()
    return run
