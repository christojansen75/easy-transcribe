"""Pre-download Whisper models into the project's ./models folder.

Run this ONCE on a machine that has internet, then copy the whole project
(including the ./models folder) to your offline / private-network machine. The
app's "Offline" mode will then load the model locally with zero network access.

Usage:
    python download_models.py            # downloads the default 'small' model
    python download_models.py small medium
    python download_models.py tiny base small medium large-v3
"""

import os
import sys

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def main(sizes):
    from faster_whisper import WhisperModel

    os.makedirs(MODELS_DIR, exist_ok=True)
    for size in sizes:
        print(f"Downloading '{size}' into {MODELS_DIR} …")
        # Instantiating with download_root caches the model files locally.
        WhisperModel(size, device="cpu", compute_type="int8", download_root=MODELS_DIR)
        print(f"  ✓ {size} ready")
    print("\nDone. Copy this whole folder (with ./models) to the offline machine,")
    print("then tick 'Offline (local models only)' in the app.")


if __name__ == "__main__":
    requested = sys.argv[1:] or ["small"]
    main(requested)
