"""Convert prepared mono audio using explicit singing-technique conditions."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("-c", "--config_path", default="configs/config.json")
    parser.add_argument("--input-dir", default="raw")
    parser.add_argument("-n", "--clean_names", nargs="+", help="File names within input-dir; default: all WAVs")
    parser.add_argument("-tech", "--tech", nargs="+", type=str.lower, choices=["mix", "falsetto", "breathy", "pharyngeal", "glissando", "vibrato", "original"], default=["vibrato"])
    parser.add_argument("--speaker-id", type=int, help="Target singer ID from the checkpoint's training map")
    parser.add_argument("-t", "--trans", type=int, default=0, help="Transpose F0 and MIDI by semitones")
    parser.add_argument("-d", "--device", default=None)
    parser.add_argument("-ns", "--noice_scale", type=float, default=0.4)
    parser.add_argument("-a", "--auto_predict_f0", action="store_true")
    parser.add_argument("-od", "--output_dir", default="results")
    args = parser.parse_args()

    import soundfile as sf
    import torch
    import utils
    from data_utils import TECHNIQUES, load_sample, read_json
    from models import SynthesizerTrn

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    hps = utils.get_hparams_from_file(args.config_path)
    model = SynthesizerTrn(hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length, sampling_rate=hps.data.sampling_rate, **hps.model).to(device)
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
    # A mismatched checkpoint must fail, rather than silently keeping random layers.
    model.load_state_dict(checkpoint.get("model", checkpoint), strict=True)
    model.eval()
    input_dir = Path(args.input_dir)
    files = [input_dir / (name if Path(name).suffix else name + ".wav") for name in args.clean_names] if args.clean_names else sorted(p for p in input_dir.iterdir() if p.suffix.lower() == ".wav")
    if not files:
        parser.error(f"No WAV files in {input_dir}")
    speaker_map = read_json(hps.data.speaker_map) if args.speaker_id is None else None
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for path in files:
            f0, _, _, singer, uv, features, note, ph, tech, _ = load_sample(path, hps, speaker_map, args.speaker_id)
            f0 = f0 * 2 ** (args.trans / 12)
            shifted_note = torch.where(note > 0, note + args.trans, note)
            if (shifted_note < 0).any() or (shifted_note > 127).any():
                raise ValueError("Transposed notes fall outside MIDI [0, 127]")
            for technique in args.tech:
                target = tech.clone() if technique == "original" else torch.zeros_like(tech)
                if technique != "original":
                    target[TECHNIQUES.index(technique)] = 1
                inputs = [x.unsqueeze(0).to(device) for x in (features, f0, uv, shifted_note, ph, target, singer)]
                audio = model.infer(*inputs[:6], g=inputs[6], noice_scale=args.noice_scale, predict_f0=args.auto_predict_f0)[0, 0]
                destination = output / f"{path.stem}_{technique}.wav"
                sf.write(destination, audio.cpu().numpy(), hps.data.sampling_rate)
                print(destination)


if __name__ == "__main__":
    main()
