from __future__ import annotations

import gc
from pathlib import Path

from .config import ModelSpec


def torch_options(spec: ModelSpec):
    import torch

    device = spec.device
    if device == "auto":
        device = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if spec.dtype == "auto":
        dtype = (
            torch.bfloat16
            if device.startswith("cuda") and torch.cuda.is_bf16_supported()
            else (torch.float16 if device.startswith(("cuda", "mps")) else torch.float32)
        )
    else:
        dtype = getattr(torch, spec.dtype)
    return device, dtype


def load_causal(spec: ModelSpec, trainable_adapter: bool = False):
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device, dtype = torch_options(spec)
    cfg = AutoConfig.from_pretrained(spec.id, revision=spec.revision, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(spec.id, revision=spec.revision, trust_remote_code=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs = {
        "revision": spec.revision,
        "dtype": dtype,
        "trust_remote_code": False,
        "attn_implementation": spec.attention_implementation,
    }
    if spec.load_in_4bit:
        if not device.startswith("cuda"):
            raise ValueError(
                "4-bit bitsandbytes quantization requires CUDA; use an unquantized CPU/MPS config"
            )
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
        )
        kwargs["device_map"] = {"": device}
    # The public Qwen3.5 checkpoint has a vision encoder, but forward/generate also accept text only.
    # An explicit supported architecture avoids assuming this checkpoint is an ordinary AutoCausalLM.
    if cfg.model_type == "qwen3_5":
        cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
        if cls is None:
            raise RuntimeError("Install the pinned Transformers version with Qwen3.5 support")
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(spec.id, **kwargs)
    if not spec.load_in_4bit:
        model.to(device)
    if spec.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, spec.adapter, is_trainable=trainable_adapter)
    return model, tokenizer


def chat_ids(tokenizer, messages, spec):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=spec.enable_thinking,
        return_dict=False,
    )


class HFJudge:
    def __init__(self, spec: ModelSpec):
        self.spec = spec
        self.model, self.tokenizer = load_causal(spec)
        self.model.eval()

    def generate(self, messages):
        import torch

        ids = chat_ids(self.tokenizer, messages, self.spec)
        if len(ids) > self.spec.max_input_tokens:
            raise ValueError(
                f"Judge input has {len(ids)} tokens; configured limit is {self.spec.max_input_tokens}. No truncation performed."
            )
        inputs = torch.tensor([ids], device=self.model.device)
        args = {
            "max_new_tokens": self.spec.max_new_tokens,
            "do_sample": self.spec.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if self.spec.do_sample:
            args.update(temperature=self.spec.temperature, top_p=self.spec.top_p)
        with torch.inference_mode():
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), **args)
        generated = output[0, len(ids) :].tolist()
        eos = self.tokenizer.eos_token_id
        return {
            "text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "input_tokens": len(ids),
            "output_tokens": len(generated),
            "truncated": len(generated) == self.spec.max_new_tokens
            and (not generated or generated[-1] != eos),
            "generation_config": self.model.generation_config.to_dict() | args,
        }

    def close(self):
        del self.model
        release_memory()


def release_memory():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass


def adapter_identity(path: str | None):
    from .io import file_hash

    if not path:
        return None
    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"Adapter directory not found: {root}")
    return {str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*")) if p.is_file()}
