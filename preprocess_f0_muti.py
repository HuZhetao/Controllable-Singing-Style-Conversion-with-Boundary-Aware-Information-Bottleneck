"""Extract frame-level F0 with Praat/Parselmouth."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", default="dataset")
    parser.add_argument("-c", "--config", default="configs/config.json")
    args = parser.parse_args()
    files = sorted(p for p in Path(args.in_dir).rglob("*") if p.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {args.in_dir}")
    import librosa
    import numpy as np
    import utils
    from tqdm import tqdm
    hps = utils.get_hparams_from_file(args.config)
    for path in tqdm(files):
        destination = Path(str(path) + ".f0.npy")
        if destination.exists():
            continue
        audio, _ = librosa.load(path, sr=hps.data.sampling_rate)
        f0 = utils.compute_f0_parselmouth(audio, sampling_rate=hps.data.sampling_rate, hop_length=hps.data.hop_length)
        np.save(destination, f0, allow_pickle=False)


if __name__ == "__main__":
    main()
