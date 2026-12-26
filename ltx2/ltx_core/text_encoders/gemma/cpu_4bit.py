"""Memory-bounded CPU encoder for the MLX Gemma 3 12B affine 4-bit release."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def unpack(packed, scales, biases):
    # Eight low-to-high nibbles per uint32. One scale and bias per 64 values.
    raw = packed.contiguous().view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(*scales.shape, 64)
    return (
        codes.float()
        .mul_(scales.float().unsqueeze(-1))
        .add_(biases.float().unsqueeze(-1))
        .flatten(-2)
    )


class PackedLinear(nn.Module):
    def __init__(self, state, prefix):
        super().__init__()
        self.packed = state[prefix + ".weight"]
        self.scales = state[prefix + ".scales"]
        self.biases = state[prefix + ".biases"]

    def forward(self, x):
        return F.linear(x, unpack(self.packed, self.scales, self.biases))


class CPUEncoder:
    def __init__(self, folder, dtype):
        from accelerate import init_empty_weights
        from transformers import AutoTokenizer, Gemma3TextConfig, Gemma3TextModel

        root = Path(folder)
        cfg = json.loads((root / "config.json").read_text())
        quant = cfg["quantization"]
        if (quant["bits"], quant["group_size"]) != (4, 64):
            raise ValueError("Expected 4-bit MLX weights with 64 values per group")
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, padding_side="left"
        )
        state = {}
        prefix = "language_model.model."
        for shard in sorted(root.glob("model*.safetensors")):
            with safe_open(str(shard), framework="pt") as f:
                for key in f.keys():
                    if key.startswith(prefix):
                        state[key.removeprefix(prefix)] = f.get_tensor(key)
        config = Gemma3TextConfig(**cfg["text_config"])
        with init_empty_weights():
            self.model = Gemma3TextModel(config)
        self.embedding = PackedLinear(state, "embed_tokens")
        self.scale = self.model.embed_tokens.embed_scale.bfloat16().float()
        for name, module in list(self.model.named_modules()):
            if isinstance(module, nn.Linear):
                self.model.set_submodule(name, PackedLinear(state, name))
            elif name != "embed_tokens" and "weight" in module._parameters:
                module.weight = nn.Parameter(
                    state[name + ".weight"].float(), requires_grad=False
                )
        self.model.eval()

    @torch.inference_mode()
    def encode_many(self, texts):
        tokens = self.tokenizer(texts, padding=True, return_tensors="pt")
        mask = tokens.attention_mask
        if mask.shape[1] > 1024:
            raise ValueError("Prompt exceeds Gemma context for DramaBox")
        ids = tokens.input_ids
        e = self.embedding
        vectors = unpack(e.packed.view(torch.int32)[ids], e.scales[ids], e.biases[ids])
        out = self.model(
            inputs_embeds=vectors * self.scale,
            attention_mask=mask,
            output_hidden_states=True,
            use_cache=False,
        )
        # The audio connector expects a multiple of 128 positions.
        left = (-mask.shape[1]) % 128
        for i in range(len(texts)):
            hidden = tuple(
                F.pad(layer[i : i + 1].to(self.dtype), (0, 0, left, 0))
                for layer in out.hidden_states
            )
            yield hidden, F.pad(mask[i : i + 1], (left, 0))

    def encode(self, text):
        return next(self.encode_many([text]))
