from __future__ import annotations
import os, math, wave, struct
from pathlib import Path

SR = 22050

# Always resolve project root = parent of this file's folder (src/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOTES = {
    "C4": 261.63, "E4": 329.63, "G4": 392.00,
    "G3": 196.00, "B3": 246.94, "D4": 293.66,
    "A3": 220.00, "E4": 329.63,  # keep E4 once is fine
}

CHORD_TONES = {
    "C:maj": ["C4","E4","G4"],
    "G:maj": ["G3","B3","D4"],
    "A:min": ["A3","C4","E4"],
    "N": [],
}

def synth_chord(tones, dur=2.0, sr=SR):
    n = int(dur * sr)
    buf = [0.0]*n
    for name in tones:
        f = NOTES[name]
        for i in range(n):
            buf[i] += math.sin(2*math.pi*f*i/sr) * 0.33
    for i in range(n):  # decay
        buf[i] *= (1.0 - i/n)
    mx = max(1e-9, max(abs(x) for x in buf))
    buf = [max(-0.99, min(0.99, x/mx)) for x in buf]
    return buf

def write_wav(path, samples, sr=SR):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        for x in samples:
            w.writeframesraw(struct.pack("<h", int(x*32767)))

def main():
    base = PROJECT_ROOT / "data" / "raw" / "SYNTH"
    (base/"audio").mkdir(parents=True, exist_ok=True)
    (base/"anno").mkdir(parents=True, exist_ok=True)

    parts = []
    parts += synth_chord(CHORD_TONES["C:maj"], 2.0)
    parts += synth_chord(CHORD_TONES["N"], 1.0)
    parts += synth_chord(CHORD_TONES["G:maj"], 2.0)
    parts += synth_chord(CHORD_TONES["A:min"], 3.0)

    wav_path = base / "audio" / "demo.wav"
    write_wav(wav_path, parts, SR)

    lab = [
        (0.00, 2.00, "C:maj"),
        (2.00, 3.00, "N"),
        (3.00, 5.00, "G:maj"),
        (5.00, 8.00, "A:min"),
    ]
    lab_path = base / "anno" / "demo.lab"
    with open(lab_path, "w", encoding="utf-8") as f:
        for s, e, l in lab:
            f.write(f"{s:.3f}\t{e:.3f}\t{l}\n")

    print("Wrote:", wav_path.resolve())
    print("Wrote:", lab_path.resolve())

if __name__ == "__main__":
    main()
