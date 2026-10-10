"""Extract Whisper encoder features. The historical filename is kept for compatibility."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", default="dataset")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    files = sorted(p for p in Path(args.in_dir).rglob("*") if p.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {args.in_dir}")
    import torch
    import whisper
    from whisper.audio import HOP_LENGTH, N_FRAMES, N_SAMPLES
    from tqdm import tqdm
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = whisper.load_model(args.model, device=device).eval()
    with torch.inference_mode():
        for path in tqdm(files):
            destination = Path(str(path) + ".wsp.pt")
            if destination.exists():
                continue
            audio = whisper.load_audio(str(path))
            length = len(audio) // HOP_LENGTH // 2
            if length == 0:
                raise ValueError(f"Too short audio: {path}")
            mel = whisper.log_mel_spectrogram(audio, padding=N_SAMPLES).unsqueeze(0)
            features = [model.encoder(mel[:, :, start:start + N_FRAMES].to(device)) for start in range(0, (mel.shape[-1] // N_FRAMES) * N_FRAMES, N_FRAMES)]
            features = torch.cat(features, dim=1)[:, :length].transpose(1, 2)
            torch.save(features.cpu(), destination)


if __name__ == "__main__":
    main()
