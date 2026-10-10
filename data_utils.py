"""Shared, validated features for training and annotation-driven inference."""
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

import utils
from modules.mel_processing import spectrogram_torch

TECHNIQUES = ("mix", "falsetto", "breathy", "pharyngeal", "glissando", "vibrato")
ROOT = Path(__file__).resolve().parent


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def annotation_features(records, tokenizer, length, sr, hop, pooling="annotation"):
    """Place annotations on the absolute frame grid; gaps remain zero/PAD."""
    if not records or pooling not in ("annotation", "phoneme", "none"):
        raise ValueError("Expected nonempty annotations and a supported pooling mode")
    note = torch.zeros(length, dtype=torch.long)
    ph = torch.zeros(length, dtype=torch.long)
    tech = torch.zeros(len(TECHNIQUES), length)
    spans = []

    def span(start, end):
        if not np.isfinite([start, end]).all() or end < start or start < 0:
            raise ValueError(f"Invalid annotation interval: {start}, {end}")
        return max(0, min(length, round(start * sr / hop))), max(0, min(length, round(end * sr / hop)))

    for item in records:
        for field, target in (("note", note), ("ph", ph)):
            values, starts, ends = item[field], item[f"{field}_start"], item[f"{field}_end"]
            if not (len(values) == len(starts) == len(ends)) or not values:
                raise ValueError(f"Mismatched or empty {field} annotation arrays")
            for value, start, end in zip(values, starts, ends):
                a, b = span(start, end)
                token = tokenizer.get(value, 1) if field == "ph" else int(value)
                if field == "note" and not 0 <= token <= 127:
                    raise ValueError(f"MIDI note outside [0, 127]: {token}")
                target[a:b] = token
                if field == "ph" and pooling == "phoneme" and b > a:
                    spans.append((a, b))
        a, b = span(item["ph_start"][0], item["ph_end"][-1])
        if pooling == "annotation" and b > a:
            spans.append((a, b))
        for channel, key in enumerate(TECHNIQUES):
            values = item.get(key, [0])
            starts, ends = item.get(f"{key}_start", []), item.get(f"{key}_end", [])
            if starts or ends:
                if not (len(values) == len(starts) == len(ends)):
                    raise ValueError(f"Mismatched {key} annotation arrays")
                for value, start, end in zip(values, starts, ends):
                    x, y = span(start, end)
                    tech[channel, x:y] = float(value)
            elif values:
                tech[channel, a:b] = float(values[0])
    if not torch.isfinite(tech).all() or (tech < 0).any() or (tech > 1).any():
        raise ValueError("Technique values must be finite and in [0, 1]")
    return note, ph, tech, spans


def load_sample(filename, hparams, speaker_map=None, speaker_id=None):
    path = Path(filename)
    data = hparams.data
    audio, sr = sf.read(path, dtype="float32")
    if sr != data.sampling_rate or audio.ndim != 1:
        raise ValueError(f"{path}: expected mono {data.sampling_rate} Hz audio, got {sr} Hz, shape {audio.shape}")
    if len(audio) <= data.filter_length or not np.isfinite(audio).all():
        raise ValueError(f"{path}: invalid or too short audio")
    audio = torch.from_numpy(audio).unsqueeze(0)
    spec = spectrogram_torch(audio, data.filter_length, sr, data.hop_length, data.win_length, center=False).squeeze(0)
    f0_path = str(path) + ".f0.npy"
    feature_path = str(path) + getattr(data, "feature_suffix", ".wsp.pt")
    raw_f0 = np.load(f0_path, allow_pickle=False).reshape(-1)
    if not len(raw_f0) or not np.isfinite(raw_f0).all() or (raw_f0 < 0).any():
        raise ValueError(f"{f0_path}: invalid F0 values")
    f0, uv = utils.interpolate_f0(raw_f0.copy())
    features = torch.load(feature_path, map_location="cpu", weights_only=True).squeeze(0).float()
    if features.ndim != 2 or features.shape[0] != hparams.model.ssl_dim or not features.shape[1]:
        raise ValueError(f"{feature_path}: expected [{hparams.model.ssl_dim}, T] features, got {list(features.shape)}")
    if not torch.isfinite(features).all():
        raise ValueError(f"{feature_path}: non-finite features")
    length = min(spec.shape[-1], len(f0))
    features = utils.repeat_expand_2d(features, len(f0))[:, :length]
    note, ph, tech, spans = annotation_features(read_json(path.with_suffix(".json")), read_json(ROOT / "phoneme_tokenizer.json"), length, sr, data.hop_length, getattr(data, "pooling", "annotation"))
    pooled = features.clone()
    for a, b in spans:
        pooled[:, a:b] = features[:, a:b].mean(dim=1, keepdim=True)
    if speaker_id is None:
        if speaker_map is None or path.name not in speaker_map:
            raise ValueError(f"Missing singer ID for {path.name}; generate the speaker map or pass --speaker-id")
        speaker_id = int(speaker_map[path.name])
    if not 0 <= speaker_id < hparams.model.n_speakers:
        raise ValueError(f"Singer ID {speaker_id} outside model.n_speakers")
    return (torch.tensor(f0[:length], dtype=torch.float32), spec[:, :length], audio[:, :length * data.hop_length],
            torch.tensor([speaker_id]), torch.tensor(uv[:length], dtype=torch.float32), pooled,
            note, ph, tech, str(path))


class TextAudioSpeakerLoader(Dataset):
    def __init__(self, audiopaths, hparams):
        self.hparams = hparams
        self.paths = [line.strip() for line in Path(audiopaths).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.paths:
            raise ValueError(f"Empty file list: {audiopaths}")
        self.speaker_map = read_json(hparams.data.speaker_map)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        sample = list(load_sample(self.paths[index], self.hparams, self.speaker_map))
        length = sample[1].shape[-1]
        limit = self.hparams.train.max_speclen
        if length > limit:
            start = random.randint(0, length - limit)
            for i in (0, 1, 4, 5, 6, 7, 8):
                sample[i] = sample[i][..., start:start + limit]
            hop = self.hparams.data.hop_length
            sample[2] = sample[2][..., start * hop:(start + limit) * hop]
        return tuple(sample)


class TextAudioCollate:
    def __call__(self, batch):
        batch = sorted(batch, key=lambda x: x[1].shape[-1], reverse=True)
        lengths = torch.tensor([s[1].shape[-1] for s in batch])
        padded = []
        for i in range(9):
            if i == 3:
                padded.append(torch.stack([s[i] for s in batch]))
                continue
            max_length = max(s[i].shape[-1] for s in batch)
            padded.append(torch.stack([torch.nn.functional.pad(s[i], (0, max_length - s[i].shape[-1])) for s in batch]))
        return (*padded, lengths, [s[9] for s in batch])
