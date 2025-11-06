from __future__ import annotations
import numpy as np
import librosa
from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_taxonomy(path: Path = PROJECT_ROOT / "conf" / "taxonomy.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    roots = cfg["roots"]
    qualities = cfg["qualities"]
    # Build mapping root:quality -> integer index
    idx_to_label = []
    label_to_idx = {}

    for r in roots:
        for q in qualities:
            if q == "N":  # N = no chord
                continue
            label_to_idx[f"{r}:{q}"] = len(idx_to_label)
            idx_to_label.append(f"{r}:{q}")

    # add "N" as last class index
    N_index = len(idx_to_label)
    label_to_idx["N"] = N_index
    idx_to_label.append("N")

    return roots, qualities, label_to_idx, idx_to_label


def parse_lab_file(lab_path: Path):
    intervals = []
    labels = []
    with open(lab_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            start, end, lab = parts
            intervals.append((float(start), float(end)))
            labels.append(lab)
    return intervals, labels


def map_label(lab: str, label_to_idx: dict[str, int]):
    lab = lab.strip()
    if lab in label_to_idx:
        return label_to_idx[lab]
    # If chord is unknown, fall back to N
    return label_to_idx["N"]


def align_to_frames(intervals, labels, n_frames, sr=22050, hop=512, label_to_idx=None):
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop)
    y_ids = np.full(n_frames, label_to_idx["N"], dtype=np.int64)

    for (s, e), lab in zip(intervals, labels):
        label_id = map_label(lab, label_to_idx)
        mask = (frame_times >= s) & (frame_times < e)
        y_ids[mask] = label_id
    return y_ids
