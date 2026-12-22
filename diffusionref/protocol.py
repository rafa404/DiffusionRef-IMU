"""Split validation and file identities for fold-local runs."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .data import N_ACTIVITIES, N_CHANNELS, N_LOCATIONS, load_json, load_norm_stats

SPLITS = {
    "index_train.npz": "train",
    "index_val_seen.npz": "val",
    "val_holdout_manifest.npz": "val",
    "test_holdout_manifest.npz": "test",
}


def save_json(path, value):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(tmp, path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_split(split, fold):
    if split["fold"] != fold:
        raise ValueError("Fold mismatch in split manifest")
    groups = {key: set(split[f"{key}_subjects"]) for key in ("train", "val", "test")}
    for key, group in groups.items():
        if not group or len(group) != len(split[f"{key}_subjects"]):
            raise ValueError(f"Invalid {key} participant list")
    if len(set.union(*groups.values())) != sum(map(len, groups.values())):
        raise ValueError("Participant overlap between splits")
    return groups


def read_holdout(path):
    doc = load_json(path)
    if doc["window_samples"] != 120:
        raise ValueError("The networks expect 120 samples per window")
    held = {int(key): set(value) for key, value in doc["activity_to_locations"].items()}
    if any(
        key not in range(1, N_ACTIVITIES + 1)
        or not sites
        or any(site not in range(N_LOCATIONS) for site in sites)
        for key, sites in held.items()
    ):
        raise ValueError("Invalid activity-location map")
    return held


def validate_bundle(root, fold, *, require_held_val=False, blind=False):
    groups = check_split(load_json(root / "split_manifest.json"), fold)
    held = read_holdout(root / "holdout_map.json")
    low, high = load_norm_stats(root)
    shape = (N_LOCATIONS, N_CHANNELS)
    if (
        low.shape != shape
        or high.shape != shape
        or not np.isfinite([low, high]).all()
        or np.any(high <= low)
    ):
        raise ValueError("Invalid fold normalization")
    names = ["split_manifest.json", "normalization.json", "holdout_map.json"]
    if blind:
        info = load_json(root / "normalization.json")
        if (
            info.get("exclude_held_cells") is not True
            or set(info.get("fit_subjects", [])) != groups["train"]
            or info.get("holdout_sha256") != digest(root / "holdout_map.json")
        ):
            raise ValueError("Blind mode requires a training-only, map-bound normalization record")
        if require_held_val:
            raise ValueError("Blind mode excludes held values from validation")
    for file, split in SPLITS.items():
        if file == "val_holdout_manifest.npz" and not require_held_val:
            continue
        with np.load(root / file, allow_pickle=False) as rows:
            columns = ["subject", "start", "label"]
            fixed = file.endswith("manifest.npz")
            if fixed:
                columns += ["src_loc", "tgt_loc"]
            lengths = {len(rows[name]) for name in columns}
            if len(lengths) != 1 or not lengths.pop():
                raise ValueError(f"Empty or misaligned rows in {file}")
            if (
                not set(rows["subject"]) <= groups[split]
                or (rows["start"] < 0).any()
                or not np.isin(rows["label"], np.arange(1, N_ACTIVITIES + 1)).all()
            ):
                raise ValueError(f"Invalid split or index in {file}")
            if fixed:
                for a, s, t in zip(rows["label"], rows["src_loc"], rows["tgt_loc"]):
                    if (
                        s not in range(N_LOCATIONS)
                        or s in held.get(a, ())
                        or t not in held.get(a, ())
                    ):
                        raise ValueError(f"Held-role mismatch in {file}")
        names.append(file)
    return {name: digest(root / name) for name in names}


def fit_normalization(
    store, train_subjects, held, *, seed, rows_per_subject=20000, exclude_held=True
):
    """Fit per-site/channel quantiles using sampled, valid training rows."""
    rng = np.random.default_rng(seed)
    samples = []
    for subject in train_subjects:
        wave, labels, valid = store.open_subject(subject)
        good = np.flatnonzero((labels > 0) & (labels <= N_ACTIVITIES))
        pick = rng.choice(good, size=min(rows_per_subject, len(good)), replace=False)
        sample = np.array(wave[pick], dtype=np.float32, copy=True)
        eligible = np.array(valid[pick], dtype=bool, copy=True)
        if exclude_held:
            for activity, sites in held.items():
                for site in sites:
                    eligible[labels[pick] == activity, site] = False
        sample[~eligible] = np.nan
        samples.append(sample)
    if not samples or not any(len(x) for x in samples):
        raise ValueError("No labeled training samples")
    values = np.concatenate(samples)
    low, high = np.nanquantile(values, [0.005, 0.995], axis=0).astype(np.float32)
    if not np.isfinite([low, high]).all():
        raise ValueError("At least one site/channel has no valid observed training values")
    high = np.where(high - low < 1e-5, low + 1e-5, high)
    return {
        "low": low.tolist(),
        "high": high.tolist(),
        "sample_rows": len(values),
        "q_low": 0.005,
        "q_high": 0.995,
        "fit_subjects": list(train_subjects),
        "exclude_held_cells": exclude_held,
    }
