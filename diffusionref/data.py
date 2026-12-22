"""Sensor labels and readers for the original compact fold indices."""

import json
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


BODY_PARTS = [
    "LowerBack",
    "RightThigh",
    "RightShank",
    "RightFoot",
    "LeftThigh",
    "LeftShank",
    "LeftFoot",
    "UpperBack",
    "Head",
    "RightShoulder",
    "RightUpperArm",
    "RightForeArm",
    "RightWrist",
    "LeftShoulder",
    "LeftUpperArm",
    "LeftForeArm",
    "LeftWrist",
]

ACTIVITY_NAMES = {
    1: "Lying",
    2: "Sitting",
    3: "Standing",
    4: "SlowWalking",
    5: "ModerateWalking",
    6: "BriskWalking",
    7: "AscendingStairs",
    8: "DescendingStairs",
    9: "Cycling",
    10: "Running",
    11: "Jumping",
    12: "Rowing",
}

N_LOCATIONS = len(BODY_PARTS)
N_CHANNELS = 6
N_ACTIVITIES = 12


def signal_columns() -> List[str]:
    cols = []
    for loc in BODY_PARTS:
        cols += [
            f"Acc_X_{loc}",
            f"Acc_Y_{loc}",
            f"Acc_Z_{loc}",
            f"Gyr_X_{loc}",
            f"Gyr_Y_{loc}",
            f"Gyr_Z_{loc}",
        ]
    return cols


def hash64(x: int) -> int:
    x = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


class MemmapStore:
    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.meta = load_json(self.cache_dir / "cache_manifest.json")
        self._signals = {}
        self._labels = {}
        self._valid = {}

    def open_subject(self, sid: int):
        sid = int(sid)
        if sid not in self._signals:
            m = self.meta["subjects"][f"P{sid:02d}"]
            n = int(m["n_rows"])
            base = self.cache_dir / f"P{sid:02d}"
            self._signals[sid] = np.memmap(
                base.with_suffix(".signals.dat"),
                dtype=np.float32,
                mode="r",
                shape=(n, N_LOCATIONS, N_CHANNELS),
            )
            self._labels[sid] = np.memmap(
                base.with_suffix(".labels.dat"), dtype=np.uint8, mode="r", shape=(n,)
            )
            self._valid[sid] = np.memmap(
                base.with_suffix(".valid.dat"), dtype=np.uint8, mode="r", shape=(n, N_LOCATIONS)
            )
        return self._signals[sid], self._labels[sid], self._valid[sid]


def load_norm_stats(run_dir):
    d = load_json(Path(run_dir) / "normalization.json")
    return np.asarray(d["low"], np.float32), np.asarray(d["high"], np.float32)


def normalize_np(x: np.ndarray, loc: int, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    lo = low[loc][:, None]
    hi = high[loc][:, None]
    y = 2.0 * (x - lo) / np.maximum(hi - lo, 1e-6) - 1.0
    return np.clip(y, -1.0, 1.0).astype(np.float32, copy=False)


def denormalize_np(y: np.ndarray, loc: int, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    lo = low[loc][:, None]
    hi = high[loc][:, None]
    return ((y + 1.0) * 0.5 * (hi - lo) + lo).astype(np.float32, copy=False)


def valid_locations(valid_win: np.ndarray, min_valid_fraction: float) -> np.ndarray:
    frac = np.asarray(valid_win, dtype=np.float32).mean(axis=0)
    return np.flatnonzero(frac >= float(min_valid_fraction)).astype(np.int64)


class PairWindowDataset(Dataset):
    """Observed source/target pairs. Held-out activity-location cells are excluded from both roles.

    Training pairs change deterministically by epoch. Validation pairs can be frozen with dynamic_pairs=False.
    """

    def __init__(
        self,
        index_path,
        cache_dir,
        norm_path,
        holdout_path,
        seed=42,
        min_valid_fraction=0.98,
        dynamic_pairs=True,
    ):
        z = np.load(index_path, mmap_mode="r")
        self.subject = z["subject"]
        self.start = z["start"]
        self.label = z["label"]
        self.store = MemmapStore(cache_dir)
        self.low, self.high = load_norm_stats(Path(norm_path).parent)
        hold = load_json(holdout_path)
        self.holdout = {int(k): set(map(int, v)) for k, v in hold["activity_to_locations"].items()}
        self.win = int(hold["window_samples"])
        self.seed = int(seed)
        self.epoch = 0
        self.min_valid_fraction = float(min_valid_fraction)
        self.dynamic_pairs = bool(dynamic_pairs)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.start)

    def _choose_pair(self, idx: int, label: int, valid_win: np.ndarray):
        good = valid_locations(valid_win, self.min_valid_fraction).tolist()
        forbidden = self.holdout.get(int(label), set())
        eligible = [x for x in good if x not in forbidden]
        if len(eligible) < 2:
            raise RuntimeError(
                f"Pairable index invariant violated at idx={idx}: only {len(eligible)} valid observed locations"
            )
        epoch_term = self.epoch * 2654435761 if self.dynamic_pairs else 0
        h = hash64(self.seed + int(idx) * 1315423911 + epoch_term)
        a = eligible[h % len(eligible)]
        rest = [x for x in eligible if x != a]
        b = rest[(h >> 17) % len(rest)]
        return int(a), int(b)

    def __getitem__(self, idx):
        idx = int(idx)
        sid = int(self.subject[idx])
        st = int(self.start[idx])
        lab = int(self.label[idx])
        sig, _, valid = self.store.open_subject(sid)
        vw = np.asarray(valid[st : st + self.win])
        src_loc, tgt_loc = self._choose_pair(idx, lab, vw)
        src = np.asarray(sig[st : st + self.win, src_loc, :], np.float32).T
        tgt = np.asarray(sig[st : st + self.win, tgt_loc, :], np.float32).T
        src = normalize_np(src, src_loc, self.low, self.high)
        tgt = normalize_np(tgt, tgt_loc, self.low, self.high)
        return {
            "src": torch.from_numpy(src.copy()),
            "tgt": torch.from_numpy(tgt.copy()),
            "activity": torch.tensor(lab, dtype=torch.long),
            "src_loc": torch.tensor(src_loc, dtype=torch.long),
            "tgt_loc": torch.tensor(tgt_loc, dtype=torch.long),
            "subject": torch.tensor(sid, dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
        }


class HeldoutManifestDataset(Dataset):
    """Fixed compositional evaluation/synthesis rows with source and target locations preselected."""

    def __init__(self, manifest_path, cache_dir, norm_path, holdout_path):
        z = np.load(manifest_path, mmap_mode="r")
        self.subject = z["subject"]
        self.start = z["start"]
        self.label = z["label"]
        self.src_loc = z["src_loc"]
        self.tgt_loc = z["tgt_loc"]
        self.store = MemmapStore(cache_dir)
        self.low, self.high = load_norm_stats(Path(norm_path).parent)
        hold = load_json(holdout_path)
        self.win = int(hold["window_samples"])

    def __len__(self):
        return len(self.start)

    def __getitem__(self, idx):
        idx = int(idx)
        sid = int(self.subject[idx])
        st = int(self.start[idx])
        lab = int(self.label[idx])
        sl = int(self.src_loc[idx])
        tl = int(self.tgt_loc[idx])
        sig, _, _ = self.store.open_subject(sid)
        src = np.asarray(sig[st : st + self.win, sl, :], np.float32).T
        tgt = np.asarray(sig[st : st + self.win, tl, :], np.float32).T
        src = normalize_np(src, sl, self.low, self.high)
        tgt = normalize_np(tgt, tl, self.low, self.high)
        return {
            "src": torch.from_numpy(src.copy()),
            "tgt": torch.from_numpy(tgt.copy()),
            "activity": torch.tensor(lab, dtype=torch.long),
            "src_loc": torch.tensor(sl, dtype=torch.long),
            "tgt_loc": torch.tensor(tl, dtype=torch.long),
            "subject": torch.tensor(sid, dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
        }
