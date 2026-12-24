import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from adapter import attach_adapter
from train import apply_lora
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.model.transformer.modality import Modality
from ltx_core.guidance.perturbations import BatchedPerturbationConfig


def tiny():
    return LTXModel(
        model_type=LTXModelType.AudioOnly,
        num_layers=1,
        audio_num_attention_heads=2,
        audio_attention_head_dim=16,
        audio_cross_attention_dim=32,
    )


class AdapterTest(unittest.TestCase):
    def test_train_reload_and_compare(self):
        torch.manual_seed(5)
        base = tiny()
        # The production builder normally fills all empty parameters from disk.
        with torch.no_grad():
            for name, param in base.named_parameters():
                if "scale_shift_table" in name:
                    param.zero_()
        initial = {k: v.clone() for k, v in base.state_dict().items()}
        positions = torch.arange(8).float()
        audio = Modality(
            latent=torch.randn(1, 8, 128),
            sigma=torch.ones(1),
            timesteps=torch.ones(1, 8),
            positions=torch.stack([positions, positions + 1], -1)[None, None],
            context=torch.randn(1, 4, 32),
        )

        def predict(net):
            return net(
                video=None,
                audio=audio,
                perturbations=BatchedPerturbationConfig.empty(1),
            )[1]

        before = predict(base).detach()
        adapted = apply_lora(base, 4, 8)
        opt = torch.optim.AdamW(adapted.parameters(), lr=1e-3)
        loss = (predict(adapted) - torch.randn_like(before)).square().mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()
        after = predict(adapted.eval()).detach()
        self.assertFalse(torch.allclose(before, after))
        with tempfile.TemporaryDirectory() as tmp:
            adapted.save_pretrained(tmp)
            path = Path(tmp) / "adapter_model.safetensors"
            restored = tiny()
            restored.load_state_dict(initial)
            merged = attach_adapter(restored, path, 4, 8)
            torch.testing.assert_close(after, predict(merged), atol=1e-5, rtol=1e-4)
            save_file({"unrelated": torch.ones(2)}, str(path))
            with self.assertRaises(ValueError):
                attach_adapter(tiny(), path, 4)

    def test_cpu_projection(self):
        from adapter import cpu_projections

        base = torch.nn.Sequential(torch.nn.Linear(1024, 1024, dtype=torch.bfloat16))
        x = torch.randn(1, 4, 1024, dtype=torch.bfloat16)
        expected = base(x)
        actual = cpu_projections(base)(x)
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.02)

    def test_packed_gemma_projection(self):
        from ltx_core.text_encoders.gemma.cpu_4bit import unpack

        packed = torch.full((1, 8), 0x76543210, dtype=torch.int32)
        out = unpack(packed, torch.tensor([[0.5]]), torch.tensor([[-1.0]]))
        torch.testing.assert_close(out, torch.arange(8).repeat(1, 8) * 0.5 - 1)

    def test_signal_checks(self):
        from audio_checks import validate_waveform

        for bad in (
            torch.zeros(1, 16000),
            torch.full((1, 16000), float("nan")),
            torch.ones(1, 16000),
            torch.randn(1, 100),
        ):
            with self.assertRaises(ValueError):
                validate_waveform(bad, 16000)
        validate_waveform(torch.randn(2, 16000) * 0.05, 16000)

    def test_short_schedule(self):
        from train import learning_rate_schedule
        from types import SimpleNamespace

        args = SimpleNamespace(lr=3e-5, steps=3, warmup_steps=0, lr_scheduler="cosine")
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=args.lr)
        scheduler = learning_rate_schedule(optimizer, args)
        rates = [scheduler.get_last_lr()[0]]
        for _ in range(args.steps):
            optimizer.step()
            scheduler.step()
            rates.append(scheduler.get_last_lr()[0])
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertAlmostEqual(rates[0], args.lr)
        self.assertAlmostEqual(rates[-1], 1e-6)
