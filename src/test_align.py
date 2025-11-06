from pathlib import Path
import numpy as np
from labels import load_taxonomy, parse_lab_file, align_to_frames
from features import PROJECT_ROOT

# Load taxonomy and chord maps
_, _, label_to_idx, idx_to_label = load_taxonomy()

# Load annotations for demo
lab_path = PROJECT_ROOT / "data" / "raw" / "SYNTH" / "anno" / "demo.lab"
intervals, labels = parse_lab_file(lab_path)

# Load CQT features (frames count defines alignment)
C = np.load(PROJECT_ROOT / "data" / "prepared" / "SYNTH" / "cqt" / "demo.cqt.npy")
n_frames = C.shape[1]

y_ids = align_to_frames(intervals, labels, n_frames, sr=22050, hop=512, label_to_idx=label_to_idx)

print("CQT:", C.shape)
print("Label array:", y_ids.shape)
print("Unique chord IDs present:", np.unique(y_ids))
print("Decoded labels:", [idx_to_label[i] for i in np.unique(y_ids)])
