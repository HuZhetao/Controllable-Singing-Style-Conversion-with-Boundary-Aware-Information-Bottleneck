"""Create reproducible file lists and singer IDs from prepared local data."""
import argparse
import json
import random
import wave
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", default="dataset")
    parser.add_argument("--output-dir", default="filelists")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--val-count", type=int, default=2)
    parser.add_argument("--test-count", type=int, default=2)
    parser.add_argument("--speaker-id", type=int, help="One singer ID for a flat directory")
    parser.add_argument("--existing-speaker-map", help="Use original basename-to-ID mapping for existing checkpoints")
    parser.add_argument("-c", "--config", default="configs/config.json")
    args = parser.parse_args()
    if args.val_count < 1 or args.test_count < 0:
        parser.error("val-count must be >= 1 and test-count >= 0")
    source = Path(args.source_dir)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    files = []
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() != ".wav":
            continue
        sidecars = [path.with_suffix(".json"), Path(str(path) + ".f0.npy"), Path(str(path) + cfg["data"].get("feature_suffix", ".wsp.pt"))]
        if not all(p.exists() for p in sidecars):
            raise FileNotFoundError(f"Missing annotations/features for {path}; preprocess before splitting")
        with wave.open(str(path)) as audio:
            if audio.getframerate() != cfg["data"]["sampling_rate"] or audio.getnchannels() != 1:
                raise ValueError(f"{path}: expected mono {cfg['data']['sampling_rate']} Hz WAV")
            if audio.getnframes() / audio.getframerate() < 0.3:
                continue
        files.append(path)
    if len(files) <= args.val_count + args.test_count:
        parser.error("Not enough prepared WAVs for nonempty training and requested validation/test splits")
    if len({p.name for p in files}) != len(files):
        parser.error("Duplicate WAV basenames; use unique names before generating basename-based singer IDs")
    parents = sorted({p.parent.relative_to(source).as_posix() for p in files})
    if args.existing_speaker_map:
        original_map = json.loads(Path(args.existing_speaker_map).read_text(encoding="utf-8"))
        speaker_map = {p.name: original_map[p.name] for p in files}
    else:
        if "." in parents and args.speaker_id is None:
            parser.error("Flat data requires --speaker-id, or organize WAVs by singer subdirectories")
        parent_ids = {name: i for i, name in enumerate(parents)}
        speaker_map = {p.name: args.speaker_id if args.speaker_id is not None else parent_ids[p.parent.relative_to(source).as_posix()] for p in files}
    if any(not isinstance(i, int) or i < 0 or i >= cfg["model"]["n_speakers"] for i in speaker_map.values()):
        parser.error("Singer IDs exceed model.n_speakers; adjust config or mapping")
    rng = random.Random(args.seed)
    rng.shuffle(files)
    val = files[:args.val_count]
    test = files[args.val_count:args.val_count + args.test_count]
    train = files[args.val_count + args.test_count:]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val), ("test", test)):
        (output / f"{name}.txt").write_text("".join(p.as_posix() + "\n" for p in split), encoding="utf-8")
    (output / "speaker_map.json").write_text(json.dumps(speaker_map, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Prepared train={len(train)}, val={len(val)}, test={len(test)} in {output}")


if __name__ == "__main__":
    main()
