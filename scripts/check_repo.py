"""Dependency-free syntax, config, and publication-file checks."""
import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    errors = []
    required = ["README.md", "README.zh-CN.md", "LICENSE", "CITATION.cff", ".gitignore", ".gitattributes", "requirements.txt", "configs/config.json", "phoneme_tokenizer.json", "docs/DATA.md", "docs/DATA.zh-CN.md", "docs/USAGE.md", "docs/USAGE.zh-CN.md", "THIRD_PARTY_NOTICES.md", "licenses/Apache-2.0.txt"]
    for name in required:
        if not (ROOT / name).is_file():
            errors.append(f"Missing {name}")
    python_files = []
    ignored_dirs = {".git", ".venv", "venv", "__pycache__", "dataset", "dataset_raw", "raw", "logs", "results", "pretrain", "checkpoints", "work"}
    for path in ROOT.rglob("*.py"):
        if ignored_dirs.intersection(path.relative_to(ROOT).parts):
            continue
        python_files.append(path)
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (SyntaxError, UnicodeError) as error:
            errors.append(str(error))
    cfg = json.loads((ROOT / "configs/config.json").read_text(encoding="utf-8"))
    if math.prod(cfg["model"]["upsample_rates"]) != cfg["data"]["hop_length"]:
        errors.append("Decoder upsampling factor must match the STFT hop length")
    if cfg["data"]["mel_fmax"] > cfg["data"]["sampling_rate"] / 2:
        errors.append("mel_fmax exceeds Nyquist")
    if cfg["model"]["hidden_channels"] % cfg["model"]["n_heads"]:
        errors.append("hidden_channels must divide evenly into attention heads")
    if cfg["train"]["segment_size"] % cfg["data"]["hop_length"]:
        errors.append("segment_size must be divisible by hop_length")
    tokenizer = json.loads((ROOT / "phoneme_tokenizer.json").read_text(encoding="utf-8"))
    if sorted(tokenizer.values()) != list(range(263)):
        errors.append("Tokenizer must match the 263-entry phoneme embedding")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        raise SystemExit(1)
    print(f"Repository checks passed: {len(python_files)} Python files, required documents and default config.")


if __name__ == "__main__":
    main()
