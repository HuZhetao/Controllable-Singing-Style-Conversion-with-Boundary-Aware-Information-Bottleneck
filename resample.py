"""Resample WAVs without trimming, so annotation timestamps stay aligned."""
import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", default="dataset_raw")
    parser.add_argument("--out_dir2", default="dataset")
    parser.add_argument("--sr2", type=int, default=24000)
    args = parser.parse_args()
    source, output = Path(args.in_dir).resolve(), Path(args.out_dir2).resolve()
    if output == source or source in output.parents:
        parser.error("Choose an output directory outside the input tree")
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {source}")
    import librosa
    import numpy as np
    import soundfile as sf
    from tqdm import tqdm
    for path in tqdm(files):
        target = output / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
        audio, sr = librosa.load(path, sr=None, mono=True)
        audio = librosa.resample(audio, orig_sr=sr, target_sr=args.sr2)
        peak = np.max(np.abs(audio)) if len(audio) else 0
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Invalid audio: {path}")
        if peak > 1:
            audio = audio * 0.98 / peak
        sf.write(target, audio, args.sr2, subtype="PCM_16")
        annotation = path.with_suffix(".json")
        if annotation.exists():
            shutil.copyfile(annotation, target.with_suffix(".json"))


if __name__ == "__main__":
    main()
