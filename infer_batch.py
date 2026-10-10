"""Render each of the six techniques with the shared inference CLI."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    entry = Path(__file__).with_name("inference_main.py")
    subprocess.run([sys.executable, str(entry), "-tech", "mix", "falsetto", "breathy", "pharyngeal", "glissando", "vibrato", *sys.argv[1:]], check=True)
