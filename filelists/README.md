# Local file lists

Run `preprocess_flist_config.py` after feature extraction to generate `train.txt`,
`val.txt`, `test.txt`, and `speaker_map.json`. They are ignored by Git.

Each list contains one WAV path per line. The speaker map uses the complete WAV
basename, including `.wav`, as the key and an integer singer ID as the value.
Singer IDs must be in `[0, model.n_speakers - 1]` and consistent with the checkpoint.
