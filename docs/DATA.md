# Data format

[中文](DATA.zh-CN.md) · [README](../README.md) · [Usage guide](USAGE.md)

## Files per utterance

| File | Contents |
| --- | --- |
| `song.wav` | Mono, 24 kHz audio; preprocessing writes PCM 16-bit WAV |
| `song.json` | List of aligned annotation records |
| `song.wav.f0.npy` | One-dimensional F0 array in Hz; zero means unvoiced |
| `song.wav.wsp.pt` | CPU tensor `[1, 1024, T]` from Whisper medium |

Set `data.feature_suffix` to the feature file suffix and `model.ssl_dim` to its
channel count. The supplied extractor uses Whisper; use the same encoder and
feature type used to train your checkpoint. WAV basenames must be unique across
all singer directories because the singer map uses the basename as its key.

The frame grid uses `sampling_rate / hop_length`, normally `24000 / 256` frames per
second. Spectrograms and F0 are cropped to a common length; encoder features are
expanded to the F0 grid using nearest-neighbor interpolation. F0 arrays must
contain finite, nonnegative values.

## JSON schema

See [examples/annotation.json](../examples/annotation.json) for a synthetic example.
Each record must have:

| Key | Type | Meaning |
| --- | --- | --- |
| `note` | Integer list | MIDI values in `[0, 127]`; zero is used for unannotated frames |
| `note_start`, `note_end` | Number lists | Absolute start/end times in seconds |
| `ph` | String list | Phoneme tokens; unknown tokens use `<UNK>` |
| `ph_start`, `ph_end` | Number lists | Absolute start/end times in seconds |
| Technique name | Number list | Values in `[0, 1]`; omitted channels default to zero |
| `<technique>_start`, `<technique>_end` | Optional number lists | Explicit technique intervals |

Each value list must match its corresponding timestamp lists. A technique with no
timestamps uses its first value over the record's phoneme span. Provide timestamp
lists to represent changing technique values within a record. Intervals must be
finite, nonnegative, ordered, and within the audio timeline for meaningful results.
Intervals use start-inclusive/end-exclusive frame slices. Gaps remain zero/PAD;
later records overwrite earlier ones in overlapping intervals.

The six technique channels are always ordered as:

```text
mix, falsetto, breathy, pharyngeal, glissando, vibrato
```

The tokenizer in `phoneme_tokenizer.json` has 263 entries. Changing the vocabulary
requires a matching phoneme embedding table and model training.

## Pooling

`data.pooling` controls semantic pooling. `annotation` averages within the span
from the first phoneme start to the last phoneme end of each record.
`phoneme` averages individual phoneme spans.
`none` leaves expanded encoder features untouched. Unannotated gaps retain their
expanded features, and empty rounded spans are skipped to prevent NaN means.

## Singer mapping and splits

`filelists/speaker_map.json` maps the complete WAV basename to a singer ID:

```json
{"unique_song_001.wav": 0, "unique_song_002.wav": 1}
```

The splitter assigns stable IDs by sorted parent-directory name. Use one direct
subdirectory per singer. Files in separate nested directories will be treated as
different singers. A flat directory needs `--speaker-id` or an existing mapping.
To reuse a checkpoint's singer IDs, pass
`--existing-speaker-map path/to/speaker_map.json`. IDs must be in
`[0, model.n_speakers)`. The default embedding table supports 30 singers.

When changing `--output-dir`, also update `data.training_files`,
`data.validation_files`, and `data.speaker_map` in the config. Paths are interpreted
relative to the working directory, so run commands from the project root.

Random utterance splitting can place excerpts from the same song in multiple
splits. For evaluation, use the relevant official split or keep songs disjoint
across the training, validation, and test sets.
