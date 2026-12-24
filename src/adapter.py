"""Shared audio LoRA loading for training, validation and synthesis."""

import torch
from safetensors.torch import load_file


def restore_adapter(model, path):
    state = load_file(str(path))
    expected = {k for k in model.state_dict() if ".lora_A." in k or ".lora_B." in k}
    mapped = {}
    for name, weight in state.items():
        if name.startswith("diffusion_model."):
            if not any(
                s in name for s in ("audio_attn1.", "audio_attn2.", "audio_ff.")
            ):
                continue
            name = "base_model.model." + name.removeprefix("diffusion_model.")
        for side in ("A", "B"):
            name = name.replace(f".lora_{side}.weight", f".lora_{side}.default.weight")
        if name in mapped or name not in expected:
            raise ValueError(f"Unexpected or duplicate adapter tensor: {name}")
        mapped[name] = weight
    if not expected or mapped.keys() != expected:
        raise ValueError(
            f"Incomplete LoRA: got {len(mapped)} of {len(expected)} tensors"
        )
    if not all(torch.isfinite(v).all() for v in mapped.values()):
        raise ValueError("Non-finite adapter weights")
    if not any(torch.count_nonzero(v) for k, v in mapped.items() if ".lora_B." in k):
        raise ValueError("Untrained LoRA: all output projections are zero")
    model.load_state_dict(mapped, strict=False)


def attach_adapter(model, path, rank, alpha=None):
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        cross = any("audio_attn2." in key for key in f.keys())
    attention = ["audio_attn1"] + (["audio_attn2"] if cross else [])
    targets = [
        f"{layer}.{proj}"
        for layer in attention
        for proj in ("to_k", "to_q", "to_v", "to_out.0")
    ]
    targets.extend(["audio_ff.net.0.proj", "audio_ff.net.2"])
    config = LoraConfig(
        r=rank,
        lora_alpha=alpha if alpha is not None else rank,
        target_modules=targets,
        bias="none",
        inference_mode=True,
    )
    adapted = get_peft_model(model, config)
    restore_adapter(adapted, path)
    return adapted.merge_and_unload(safe_merge=True).eval()


class _CPUProjection(torch.nn.Linear):
    """Keep frozen weights in BF16 and use the CPU's float32 matrix kernels."""

    def forward(self, x):
        with torch.autocast("cpu", enabled=False):
            bias = self.bias.float() if self.bias is not None else None
            return torch.nn.functional.linear(x.float(), self.weight.float(), bias).to(
                x.dtype
            )


def cpu_projections(model):
    """Replace large CPU projections before PEFT injection, retaining parameter names."""
    for name, layer in list(model.named_modules()):
        if type(layer) is not torch.nn.Linear or layer.weight.device.type != "cpu":
            continue
        if layer.weight.dtype != torch.bfloat16 or layer.weight.numel() < 1024**2:
            continue
        new = _CPUProjection(
            layer.in_features, layer.out_features, layer.bias is not None, device="meta"
        )
        new.weight, new.bias = layer.weight, layer.bias
        model.set_submodule(name, new.train(layer.training))
    return model
