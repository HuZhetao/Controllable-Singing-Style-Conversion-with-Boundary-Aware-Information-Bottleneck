# Usage guide

[中文](USAGE.zh-CN.md) · [README](../README.md) · [Data format](DATA.md)

## Configuration

Start with `configs/config.json`. Paths in the config are relative to the working
directory; run commands from the repository root.

| Parameter | Purpose |
| --- | --- |
| `train.batch_size` | Batch size per GPU |
| `train.learning_rate` | AdamW learning rate |
| `train.epochs` | Maximum training epochs |
| `train.max_speclen` | Maximum frames per training sample; longer inputs are randomly cropped |
| `train.segment_size` | Waveform samples per synthesized training segment; must be divisible by `data.hop_length` |
| `train.eval_interval` | Validation interval in optimizer steps; zero disables validation |
| `train.num_workers` | Data-loader workers |
| `train.keep_ckpts` | Number of G/D checkpoint pairs to keep; zero disables pruning |
| `data.training_files`, `data.validation_files` | Paths to one-WAV-per-line lists |
| `data.speaker_map` | WAV-basename-to-singer-ID JSON |
| `data.feature_suffix` | Feature-file suffix, default `.wsp.pt` |
| `data.pooling` | `annotation`, `phoneme`, or `none` |
| `model.ssl_dim` | Semantic feature channels; 1024 for Whisper medium |
| `model.n_speakers` | Singer embedding table size; all singer IDs must fit |
| `model.train_content_scale` | Semantic-branch scale during training |
| `model.infer_content_scale` | Semantic-branch scale during inference |

The decoder's total upsampling factor must equal `data.hop_length`.
The default audio configuration uses 24 kHz, a 256-sample hop and 80 mel channels.

## Dataset splitting

Run the splitter after creating JSON, F0 and semantic-feature files:

```bash
python preprocess_flist_config.py --source_dir dataset --seed 1234 --val-count 2 --test-count 2
```

It creates `filelists/train.txt`, `val.txt`, `test.txt`, and `speaker_map.json`.
Use one direct subdirectory per singer. A flat dataset requires `--speaker-id`
or a supplied singer map:

```bash
python preprocess_flist_config.py --source_dir dataset --existing-speaker-map path/to/speaker_map.json
```

If using `--output-dir`, update the three list/map paths in the config.
For evaluation, use the appropriate official or song-disjoint splits; random
utterance splitting can place excerpts from the same song in different splits.

## Training and checkpoints

```bash
python train.py -c configs/config.json -m experiment
python train.py -c configs/config.json -m experiment --resume
```

Use a new run name when starting a new experiment. The trainer saves `G_<step>.pth`
and `D_<step>.pth` at epoch boundaries. Resume requires a matching pair with model,
optimizer, scheduler and global-step state, and continues at the next epoch.
Keep the same architecture, singer mapping and training configuration.

`--max-steps N` limits the total optimizer-step count. A mid-epoch stop also resumes
at the next epoch. `--device cpu` is available for small execution checks;
CUDA is recommended for training.

## Inference options

```bash
python inference_main.py -m path/to/G_checkpoint.pth -c path/to/config.json --input-dir raw --speaker-id 0 -tech vibrato
```

| Option | Purpose |
| --- | --- |
| `-m`, `--model_path` | Conversion checkpoint |
| `-c`, `--config_path` | Matching model configuration |
| `--input-dir` | Prepared input directory; default `raw` |
| `-n`, `--clean_names` | Input names within that directory; omitted means all WAVs |
| `--speaker-id` | Target singer ID; omitted means look up the input basename in the configured map |
| `-tech`, `--tech` | One or more technique names, or `original` |
| `-t`, `--trans` | Transpose F0 and MIDI by semitones |
| `-d`, `--device` | Device such as `cuda`, `cuda:0`, or `cpu`; default selects automatically |
| `-ns`, `--noice_scale` | Sampling noise scale; default 0.4 |
| `-a`, `--auto_predict_f0` | Enable the learned F0 predictor; it can change the melody |
| `-od`, `--output_dir` | Output directory; default `results` |

A named technique activates its channel over the whole input and generates one
output file. `original` uses the input's frame-level technique matrix.
These technique names condition the model; they do not enable a separate rule-based
vibrato or glissando pitch processor. Output audio is 24 kHz.

## Using a checkpoint

Inspect its tensor dimensions:

```bash
python scripts/inspect_checkpoint.py path/to/G_checkpoint.pth
```

Set `model.ssl_dim` to `pre.weight.shape[1]` and `model.n_speakers` to
`emb_g.weight.shape[0]`. Keep the rest of the architecture and phoneme tokenizer
consistent with the checkpoint. Use the same encoder and feature type used for
training; matching the channel count alone does not make different encoders
interchangeable. Singer IDs must also match the training map.

## Common errors

| Error | What to check |
| --- | --- |
| Missing annotations/features | Every WAV needs `.json`, `.wav.f0.npy`, and the configured feature sidecar |
| Feature channel mismatch | Match the encoder output, `model.ssl_dim`, and checkpoint projection |
| Missing singer ID | Supply `--speaker-id` or a complete basename mapping |
| Checkpoint size/key mismatch | Use the checkpoint's architecture and tokenizer |
| Unexpected sampling rate | Resample to mono 24 kHz before preprocessing |
| Too few files for splitting | Keep a nonempty training split and reduce validation/test counts |
| CUDA unavailable | Install a suitable PyTorch CUDA build or select CPU for inference |
| FFmpeg not found | Install FFmpeg and add it to `PATH` |

Run `python <entry-point>.py --help` for the supported options.
