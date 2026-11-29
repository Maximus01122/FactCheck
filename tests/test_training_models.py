import json

import pytest

pytestmark = pytest.mark.models


@pytest.fixture
def local_model(tmp_path):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    torch.set_num_threads(1)
    backend = Tokenizer(
        WordLevel(
            {
                "[PAD]": 0,
                "[EOS]": 1,
                "[UNK]": 2,
                "Ada": 3,
                "2020": 4,
                "SUPPORTS": 5,
                "REFUTES": 6,
            },
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    tokenizer.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    path = tmp_path / "tiny_model"
    tokenizer.save_pretrained(path)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=7,
            n_positions=4096,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=1,
            pad_token_id=0,
        )
    )
    model.save_pretrained(path)
    return path


def test_completion_mask_and_log_probability(local_model):
    import torch
    from factcheck.config import ModelSpec
    from factcheck.models import load_causal
    from factcheck.training import (
        CompletionCollator,
        completion_logps,
        completion_tokens,
        dpo_loss,
        model_completion_logps,
    )

    spec = ModelSpec(id=str(local_model), device="cpu", dtype="float32")
    model, tokenizer = load_causal(spec)
    row = completion_tokens(tokenizer, [{"role": "user", "content": "Ada"}], "2020", spec, 200)
    assert row["labels"][-2:] == [4, 1] and all(x == -100 for x in row["labels"][:-2])
    batch = CompletionCollator(tokenizer.pad_token_id)([row])
    values = completion_logps(model(**batch).logits, batch["labels"])
    assert values.shape == (1,) and torch.isfinite(values).all()
    model.eval()
    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    full = completion_logps(model(**inputs).logits, labels)
    compact = model_completion_logps(model, inputs, labels)
    assert torch.allclose(full, compact, atol=1e-5)
    from factcheck.models import HFJudge

    judge = HFJudge(spec.model_copy(update={"max_new_tokens": 2}))
    generated = judge.generate([{"role": "user", "content": "Ada"}])
    assert generated["output_tokens"] <= 2 and generated["generation_config"]["max_new_tokens"] == 2
    judge.close()
    chosen = torch.tensor([-1.0], requires_grad=True)
    rejected = torch.tensor([-3.0], requires_grad=True)
    loss = dpo_loss(chosen, rejected, torch.tensor([-2.0]), torch.tensor([-2.0]), 0.1)
    loss.backward()
    assert chosen.grad.item() < 0 and rejected.grad.item() > 0
    with pytest.raises(ValueError, match="no truncation"):
        completion_tokens(tokenizer, [{"role": "user", "content": "Ada"}], "2020", spec, 1)


def test_real_sft_checkpoint_resume_and_dpo(project, local_model, monkeypatch):
    from transformers import Trainer as OriginalTrainer, TrainerCallback
    from factcheck.config import ModelSpec
    from factcheck.training import train

    project.judge = ModelSpec(id=str(local_model), device="cpu", dtype="float32", max_input_tokens=4096)
    t = project.training
    t.condition = "J0"
    t.max_length = 4096
    t.max_steps = 2
    t.gradient_accumulation_steps = 1
    t.gradient_checkpointing = True
    t.lora_targets = ["c_attn", "c_proj"]
    t.save_steps = t.eval_steps = t.logging_steps = 1
    t.extra_arguments = {"use_cpu": True, "optim": "adamw_torch", "disable_tqdm": True}

    class StopOnce(TrainerCallback):
        armed = True

        def on_step_end(self, args, state, control, **kwargs):
            if type(self).armed:
                type(self).armed = False
                control.should_training_stop = True
            return control

    class InterruptibleTrainer(OriginalTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(StopOnce())

    monkeypatch.setattr("transformers.Trainer", InterruptibleTrainer)
    sft = train(project)
    assert (sft / "checkpoints/checkpoint-1/optimizer.pt").exists()
    assert not (sft / "checkpoints/checkpoint-2").exists()
    train(project, resume_run=str(sft))
    assert (sft / "checkpoints/checkpoint-2/optimizer.pt").exists()
    assert (sft / "final/adapter_model.safetensors").exists()
    project.judge = project.judge.model_copy(update={"adapter": str(sft / "final")})
    t.method = "dpo"
    t.preference_strategy = "label_flip"  # Explicit synthetic smoke fixture, not empirical preferences.
    t.max_steps = 2
    StopOnce.armed = True
    dpo = train(project)
    refs = json.loads((dpo / "reference_logps.json").read_text())
    assert refs["values"]["train"] and len(refs["values"]["train"][0]) == 2
    train(project, resume_run=str(dpo))
    assert (dpo / "checkpoints/checkpoint-2/optimizer.pt").exists()
    assert json.loads((dpo / "reference_logps.json").read_text()) == refs
    assert (dpo / "final/adapter_model.safetensors").exists()
    assert json.loads((dpo / "training_data_summary.json").read_text())["preference_strategy"] == "label_flip"


def test_qwen35_text_only_architecture(tmp_path, local_model, project):
    """Exercise the real Qwen3.5 class, with random tiny weights and no network."""
    import torch
    from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Tokenizer
    from tokenizers.pre_tokenizers import ByteLevel
    from factcheck.config import ModelSpec
    from factcheck.models import load_causal

    text = {
        "vocab_size": 259,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "layer_types": ["full_attention", "linear_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "max_position_embeddings": 512,
    }
    vision = {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 32,
        "patch_size": 2,
        "temporal_patch_size": 1,
        "num_position_embeddings": 16,
    }
    cfg = Qwen3_5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=20,
        video_token_id=21,
        vision_start_token_id=22,
        vision_end_token_id=23,
    )
    model = Qwen3_5ForConditionalGeneration(cfg)
    path = tmp_path / "tiny_qwen35"
    model.save_pretrained(path)
    vocabulary = {char: i for i, char in enumerate(sorted(ByteLevel.alphabet()))}
    vocabulary.update({"[PAD]": 256, "[EOS]": 257, "[UNK]": 258})
    tokenizer = Qwen3_5Tokenizer(
        vocab=vocabulary, merges=[], pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    tokenizer.chat_template = AutoTokenizer.from_pretrained(local_model).chat_template
    tokenizer.save_pretrained(path)
    loaded, _ = load_causal(ModelSpec(id=str(path), device="cpu", dtype="float32"))
    output = loaded(input_ids=torch.tensor([[3, 4, 1]]), attention_mask=torch.ones((1, 3), dtype=torch.long))
    assert output.logits.shape == (1, 3, 259)
    assert type(loaded).__name__ == "Qwen3_5ForConditionalGeneration"
    from factcheck.training import train

    project.path(project.prompt).write_text("Assess support from the supplied evidence. Return JSON.")

    project.judge = ModelSpec(id=str(path), device="cpu", dtype="float32", max_input_tokens=4096)
    t = project.training
    t.condition = "J0"
    t.max_steps = 1
    t.max_length = 4096
    t.gradient_accumulation_steps = 1
    t.gradient_checkpointing = True
    t.save_steps = t.eval_steps = t.logging_steps = 1
    t.extra_arguments = {"use_cpu": True, "optim": "adamw_torch", "disable_tqdm": True}
    run = train(project)
    assert (run / "final/adapter_model.safetensors").exists()
