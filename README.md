# Crazy Style Conversion

[![Paper](https://img.shields.io/badge/arXiv-2604.05526-b31b1b.svg)](https://arxiv.org/abs/2604.05526)
[![Audio demos](https://img.shields.io/badge/audio-demos-blue.svg)](https://csscbaib.netlify.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Research code for **Controllable Singing Style Conversion with Boundary-Aware
Information Bottleneck**, associated with SVCC2025 System S4.

[中文](README.zh-CN.md) · [Usage guide](docs/USAGE.md) ·
[Data format](docs/DATA.md) · [Paper](https://arxiv.org/pdf/2604.05526) ·
[Audio demos](https://csscbaib.netlify.app/)

The model conditions a VITS-style converter and NSF-HiFiGAN decoder on semantic
features, phonemes, MIDI notes, F0/voicing, singer identity, and a frame-level
technique matrix. It generates mono singing audio at 24 kHz.

| Technique | Argument |
| --- | --- |
| Mixed voice | `mix` |
| Falsetto | `falsetto` |
| Breathiness | `breathy` |
| Pharyngeal voice | `pharyngeal` |
| Glissando | `glissando` |
| Vibrato | `vibrato` |

## Installation

Use Python 3.10–3.12. Install a suitable [PyTorch build](https://pytorch.org/get-started/locally/)
for your device, and install [FFmpeg](https://ffmpeg.org/) on `PATH`.
CUDA is recommended for training and Whisper feature extraction.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the following commands from the repository root.
Datasets and pretrained conversion checkpoints must be obtained separately.

## Prepare data

Place WAVs and matching JSON annotations in one subdirectory per singer.
Use unique WAV basenames across the dataset.

```text
dataset_raw/
  singer_a/
    song_a_001.wav
    song_a_001.json
  singer_b/
    song_b_001.wav
    song_b_001.json
```

See the [annotation format](docs/DATA.md) and [example JSON](examples/annotation.json).

```bash
python resample.py --in_dir dataset_raw --out_dir2 dataset --sr2 24000
python preprocess_wsp_f0_muti.py --in_dir dataset --model medium
python preprocess_f0_muti.py --in_dir dataset -c configs/config.json
python preprocess_flist_config.py --source_dir dataset
```

The pipeline creates mono 24 kHz audio, Whisper features, F0 arrays, train/validation/test
lists, and a singer map. Whisper downloads its model on first use.
The default `medium` encoder produces 1024 channels, matching `model.ssl_dim`.
The splitter reserves two utterances each for validation and testing; use
`--val-count` and `--test-count` to change this. A flat single-singer directory
requires `--speaker-id 0`.

## Train

```bash
python train.py -c configs/config.json -m experiment
```

Weights, the run configuration, and TensorBoard events are saved to `logs/experiment/`.
Tune `train.batch_size` for your GPU memory; it is the batch size per GPU.
Available CUDA GPUs are used automatically.

```bash
# Resume at the next epoch
python train.py -c configs/config.json -m experiment --resume
```

See the [usage guide](docs/USAGE.md) for configuration and checkpoint requirements.

## Inference

Prepare the following files for each input:

```text
raw/
  example.wav
  example.json
  example.wav.wsp.pt
  example.wav.f0.npy
```

The WAV must be mono, 24 kHz. Supply aligned phoneme/MIDI annotations in JSON;
these commands do not generate alignments from arbitrary audio.
Extract features using the preprocessing commands with `--in_dir raw`.
Use a checkpoint and its matching configuration, replacing `G_1000.pth` below
with your checkpoint filename. Select a target singer ID from its training map.

```bash
python inference_main.py -m logs/experiment/G_1000.pth -c logs/experiment/config.json -n example.wav --speaker-id 0 -tech vibrato breathy
```

Each requested technique produces a separate WAV in `results/`.
To render all six techniques:

```bash
python infer_batch.py -m logs/experiment/G_1000.pth -c logs/experiment/config.json --speaker-id 0
```

Use `-tech original` to keep the input annotation's technique pattern,
`-t 2` to transpose F0 and MIDI by two semitones, `-d cpu` for CPU inference,
and `-od path/to/output` to choose an output directory.

## Project layout

```text
configs/                 Model and training configuration
modules/                 Network layers and optional pitch predictors
vdecoder/                NSF-HiFiGAN decoder
filelists/               Generated splits and singer mapping
examples/                Annotation example
scripts/                 Repository and checkpoint inspection tools
tests/                   Synthetic pipeline tests
docs/                    Usage and data-format guides
train.py                 Training entry point
inference_main.py        Technique-controlled inference
infer_batch.py           Six-technique batch inference
preprocess_*.py          Feature extraction and dataset splitting
resample.py              Audio resampling
```

## Checks

```bash
python scripts/check_repo.py
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{hu2026controllable,
  title={Controllable Singing Style Conversion with Boundary-Aware Information Bottleneck},
  author={Zhetao Hu and Yiquan Zhou and Wenyu Wang and Zhiyu Wu and Xin Gao and Jihua Zhu},
  year={2026},
  eprint={2604.05526},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2604.05526}
}
```

## License and acknowledgments

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
The project uses components from the VITS/so-vits-svc family and NSF-HiFiGAN,
with Whisper for semantic feature extraction.
