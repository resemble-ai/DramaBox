import json
import tempfile
import unittest
import wave
from pathlib import Path

from src.preprocess import parse_manifest, parse_tsv, write_speaker_index


class ManifestTest(unittest.TestCase):
    def test_missing_duration_and_filtered_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with wave.open(str(folder / "voice.wav"), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes(96000))
            path = folder / "data.jsonl"
            path.write_text(
                json.dumps(
                    dict(audio_filepath="voice.wav", text="hello", speaker="alex")
                )
            )
            samples = parse_manifest(path, tmp)
            self.assertEqual(samples[0]["duration"], 3)
            samples[0]["global_idx"] = 7
            index = folder / "index.txt"
            write_speaker_index(samples, index)
            self.assertEqual(index.read_text().split("~")[:2], ["7", "alex"])
            path.write_text("voice.wav\thello\n")
            self.assertEqual(parse_tsv(path, tmp)[0]["duration"], 3)
            with self.assertRaises(ValueError):
                write_speaker_index([], index)
