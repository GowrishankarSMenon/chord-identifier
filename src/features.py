from __future__ import annotations
from pathlib import Path
import traceback
import numpy as np
import librosa

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_audio(path: Path, sr: int = 22050):
    y, sr = librosa.load(str(path), sr=sr, mono=True)
    y = librosa.util.normalize(y)
    return y, sr


def hpss_and_detune(y: np.ndarray, sr: int):
    y_harm, _ = librosa.effects.hpss(y)
    try:
        tuning = float(librosa.estimate_tuning(y=y_harm, sr=sr))  # semitones (±)
    except Exception:
        tuning = 0.0
    if not np.isfinite(tuning):
        tuning = 0.0
    # NOTE: keyword-only args in librosa 0.10+
    try:
        y_corr = librosa.effects.pitch_shift(y_harm, sr=sr, n_steps=-tuning)
    except TypeError:
        # Fallback if API differs: just skip detuning
        y_corr = y_harm
    return y_corr



def cqt_image(y: np.ndarray, sr: int, bins_per_oct: int = 24, n_octaves: int = 6, hop: int = 512):
    fmin = librosa.note_to_hz("C2")
    n_bins = bins_per_oct * n_octaves
    C = librosa.cqt(
        y,
        sr=sr,
        hop_length=hop,
        fmin=fmin,
        n_bins=n_bins,
        bins_per_octave=bins_per_oct,
    )
    C = np.abs(C).astype(np.float32)
    # log-power
    C = librosa.power_to_db(C**2, ref=np.max)
    # per-frame normalize
    C = (C - C.mean(axis=0, keepdims=True)) / (C.std(axis=0, keepdims=True) + 1e-6)
    return C  # shape: (freq_bins, frames)


def extract_and_save(audio_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_files = []
    for ext in (".wav", ".mp3", ".flac", ".ogg", ".m4a"):
        audio_files += list(audio_dir.glob(f"*{ext}"))

    if not audio_files:
        print(f"[!] No audio files found in: {audio_dir.resolve()}")
        return

    for fn in audio_files:
        try:
            print(f"[+] Processing: {fn.name}")
            y, sr = load_audio(fn)
            y = hpss_and_detune(y, sr)
            C = cqt_image(y, sr)
            out_path = out_dir / f"{fn.stem}.cqt.npy"
            np.save(out_path, C)
            print(f"    -> Saved {out_path.name}  shape={C.shape}")
        except Exception as e:
            print(f"[x] Failed on {fn.name}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    # Defaults to the synthetic file you just generated
    audio_dir = PROJECT_ROOT / "data" / "raw" / "SYNTH" / "audio"
    out_dir = PROJECT_ROOT / "data" / "prepared" / "SYNTH" / "cqt"
    print("Audio dir:", audio_dir.resolve())
    print("Out dir  :", out_dir.resolve())
    extract_and_save(audio_dir, out_dir)
