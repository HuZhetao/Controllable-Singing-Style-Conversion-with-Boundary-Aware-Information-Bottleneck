"""Synthetic checks of alignment, feature contracts, and generator gradients."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import utils
from data_utils import annotation_features, load_sample, TextAudioCollate
from models import SynthesizerTrn

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def tiny_config():
    cfg = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
    cfg["model"].update(inter_channels=16, hidden_channels=16, filter_channels=32, n_layers=1, gin_channels=8, ssl_dim=8, n_speakers=3, upsample_initial_channel=32)
    cfg["train"].update(segment_size=4096, max_speclen=80, eval_interval=0, epochs=2)
    return cfg


def fixture(directory, name="sample"):
    cfg = tiny_config()
    duration = 1.0
    t = np.arange(24000) / 24000
    path = Path(directory) / f"{name}.wav"
    sf.write(path, np.sin(2 * np.pi * 220 * t) * 0.1, 24000, subtype="PCM_16")
    np.save(str(path) + ".f0.npy", np.full(93, 220, dtype=np.float32))
    torch.save(torch.randn(1, 8, 50), str(path) + ".wsp.pt")
    annotation = [{"note": [57], "note_start": [0.0], "note_end": [duration], "ph": ["a"], "ph_start": [0.0], "ph_end": [duration], "mix": [1], "falsetto": [0], "breathy": [0], "pharyngeal": [0], "glissando": [0], "vibrato": [0]}]
    path.with_suffix(".json").write_text(json.dumps(annotation), encoding="utf-8")
    return path, utils.HParams(**cfg)


class PipelineTests(unittest.TestCase):
    def test_timestamp_gaps_and_phoneme_pooling(self):
        records = [{"note": [60], "note_start": [0.2], "note_end": [0.8], "ph": ["a", "b"], "ph_start": [0.2, 0.5], "ph_end": [0.5, 0.8], "vibrato": [1]}]
        note, ph, tech, spans = annotation_features(records, {"a": 2, "b": 3}, 10, 10, 1, "phoneme")
        self.assertEqual(note.tolist(), [0, 0, 60, 60, 60, 60, 60, 60, 0, 0])
        self.assertEqual(ph.tolist(), [0, 0, 2, 2, 2, 3, 3, 3, 0, 0])
        self.assertEqual(spans, [(2, 5), (5, 8)])
        self.assertEqual(tech[5].tolist(), [0, 0, 1, 1, 1, 1, 1, 1, 0, 0])

    def test_invalid_annotations_fail(self):
        records = [{"note": [60], "note_start": [0], "note_end": [], "ph": ["a"], "ph_start": [0], "ph_end": [1]}]
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            annotation_features(records, {}, 10, 10, 1)

    def test_load_and_collate_include_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path, hps = fixture(directory)
            sample = load_sample(path, hps, {path.name: 1})
            frames = sample[1].shape[-1]
            self.assertEqual(sample[2].shape[-1], frames * 256)
            for index in (0, 4, 5, 6, 7, 8):
                self.assertEqual(sample[index].shape[-1], frames)
                self.assertTrue(torch.isfinite(sample[index]).all())
            batch = TextAudioCollate()([sample, sample])
            self.assertEqual(len(batch), 11)
            self.assertEqual(batch[3].shape, (2, 1))
            self.assertEqual(batch[10], [str(path), str(path)])

    def test_feature_width_and_singer_id_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path, hps = fixture(directory)
            with self.assertRaisesRegex(ValueError, "Missing singer ID"):
                load_sample(path, hps, {})
            torch.save(torch.zeros(1, 256, 50), str(path) + ".wsp.pt")
            with self.assertRaisesRegex(ValueError, "expected \\[8, T\\]"):
                load_sample(path, hps, {path.name: 1})

    def test_generator_gradients_and_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            path, hps = fixture(directory)
            f0, spec, _, singer, uv, features, note, ph, tech, lengths, _ = TextAudioCollate()([load_sample(path, hps, {path.name: 1})])
            model = SynthesizerTrn(513, 16, sampling_rate=24000, **hps.model)
            initial = model.pre.weight.detach().clone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            result = model(features, f0, uv, spec, note, ph, tech, g=singer, c_lengths=lengths, spec_lengths=lengths)
            audio, _, _, latent, pred_f0, _, target_f0 = result
            loss = audio.square().mean() + (pred_f0 - target_f0).square().mean() + latent[2].square().mean()
            loss.backward()
            optimizer.step()
            self.assertEqual(audio.shape, (1, 1, 4096))
            self.assertTrue(torch.isfinite(loss))
            self.assertFalse(torch.equal(initial, model.pre.weight.detach()))
            model.eval()
            with torch.inference_mode():
                output = model.infer(features, f0, uv, note, ph, tech, g=singer)
                predicted = model.infer(features, f0, uv, note, ph, tech, g=singer, predict_f0=True)
            self.assertEqual(output.shape[-1], features.shape[-1] * 256)
            self.assertTrue(torch.isfinite(output).all())
            self.assertTrue(torch.isfinite(predicted).all())


if __name__ == "__main__":
    unittest.main()
