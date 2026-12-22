"""Build the historical memmap cache from participant CSVs."""

import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .data import (
    ACTIVITY_NAMES,
    BODY_PARTS,
    N_ACTIVITIES,
    N_CHANNELS,
    N_LOCATIONS,
    MemmapStore,
    hash64,
    load_json,
    signal_columns,
    valid_locations,
)
from .protocol import (
    digest,
    fit_normalization,
    read_holdout,
    save_json,
    validate_bundle,
)


def cache_subject(csv_path: Path, sid: int, cache_dir: Path, cfg: dict):
    base = cache_dir / f"P{sid:02d}"
    meta_path = base.with_suffix(".meta.json")
    sig_path = base.with_suffix(".signals.dat")
    lbl_path = base.with_suffix(".labels.dat")
    val_path = base.with_suffix(".valid.dat")
    if meta_path.exists() and sig_path.exists() and lbl_path.exists() and val_path.exists():
        meta = load_json(meta_path)
        if meta.get("source_size_bytes") == csv_path.stat().st_size:
            return meta
    cols = ["Activity"] + signal_columns()
    tmp_sig = Path(str(sig_path) + ".tmp")
    tmp_lbl = Path(str(lbl_path) + ".tmp")
    tmp_val = Path(str(val_path) + ".tmp")
    for p in [tmp_sig, tmp_lbl, tmp_val]:
        if p.exists():
            p.unlink()
    n_rows = 0
    nonfinite = 0
    invalid_labels = 0
    label_counts = Counter()
    t0 = time.time()
    with open(tmp_sig, "wb") as fs, open(tmp_lbl, "wb") as fl, open(tmp_val, "wb") as fv:
        for df in pd.read_csv(csv_path, usecols=cols, chunksize=int(cfg["csv_chunksize"])):
            a = df["Activity"].to_numpy(np.float32, copy=False)
            labels = np.rint(np.nan_to_num(a, nan=0.0)).astype(np.int16)
            bad = (labels < 0) | (labels > 12) | (np.abs(a - labels) > 1e-3)
            invalid_labels += int(bad.sum())
            labels[bad] = 0
            labels = labels.astype(np.uint8)
            for k, v in zip(*np.unique(labels, return_counts=True)):
                label_counts[int(k)] += int(v)
            x = (
                df[signal_columns()]
                .to_numpy(np.float32, copy=False)
                .reshape(-1, N_LOCATIONS, N_CHANNELS)
            )
            finite = np.isfinite(x).all(axis=2)
            nonfinite += int((~np.isfinite(x)).sum())
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            x.tofile(fs)
            labels.tofile(fl)
            finite.astype(np.uint8).tofile(fv)
            n_rows += len(df)
    os.replace(tmp_sig, sig_path)
    os.replace(tmp_lbl, lbl_path)
    os.replace(tmp_val, val_path)
    meta = {
        "subject": sid,
        "n_rows": n_rows,
        "source_size_bytes": csv_path.stat().st_size,
        "nonfinite_values": nonfinite,
        "invalid_label_rows": invalid_labels,
        "label_counts": {str(k): int(v) for k, v in sorted(label_counts.items())},
        "seconds": time.time() - t0,
        "signal_dtype": "float32",
        "valid_dtype": "uint8",
    }
    save_json(meta_path, meta)
    return meta


def enumerate_windows(subjects, store: MemmapStore, win: int, stride: int):
    ss, starts, labs = [], [], []
    for sid in subjects:
        _, labels, _ = store.open_subject(int(sid))
        y = np.asarray(labels)
        change = np.flatnonzero(y[1:] != y[:-1]) + 1
        bounds = np.concatenate(([0], change, [len(y)]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            lab = int(y[a])
            if lab < 1 or lab > N_ACTIVITIES or b - a < win:
                continue
            st = np.arange(a, b - win + 1, stride, dtype=np.int64)
            ss.extend([int(sid)] * len(st))
            starts.extend(st.tolist())
            labs.extend([lab] * len(st))
    return np.asarray(ss, np.uint8), np.asarray(starts, np.int32), np.asarray(labs, np.uint8)


def save_index(path, subject, start, label):
    np.savez(
        path,
        subject=np.asarray(subject, np.uint8),
        start=np.asarray(start, np.int32),
        label=np.asarray(label, np.uint8),
    )


def filter_index(subject, start, label, store, win, holdout, min_valid, mode):
    keep = np.zeros(len(label), dtype=bool)
    # Process subject-wise to reuse memmaps.
    for sid in np.unique(subject):
        ids = np.flatnonzero(subject == sid)
        _, _, valid = store.open_subject(int(sid))
        for i in ids:
            st = int(start[i])
            lab = int(label[i])
            good = valid_locations(np.asarray(valid[st : st + win]), min_valid).tolist()
            observed = [x for x in good if x not in holdout[lab]]
            if mode == "pair":
                keep[i] = len(observed) >= 2
            elif mode == "har":
                keep[i] = len(observed) >= 1
            elif mode == "any":
                keep[i] = len(good) >= 1
            else:
                raise ValueError(mode)
    return subject[keep], start[keep], label[keep]


def sample_index_stratified(subject, start, label, n_total, seed):
    groups = defaultdict(list)
    for i, (s, a) in enumerate(zip(subject, label)):
        groups[(int(s), int(a))].append(i)
    keys = sorted(groups)
    n_total = min(int(n_total), len(label))
    base = n_total // max(len(keys), 1)
    rem = n_total % max(len(keys), 1)
    selected, used = [], set()
    for gi, key in enumerate(keys):
        ids = np.asarray(groups[key], dtype=np.int64)
        rng = np.random.default_rng((hash64(seed + key[0] * 10007 + key[1] * 101) & 0xFFFFFFFF))
        ids = ids[rng.permutation(len(ids))]
        q = base + (1 if gi < rem else 0)
        take = ids[: min(q, len(ids))]
        selected.extend(take.tolist())
        used.update(map(int, take))
    if len(selected) < n_total:
        rest = np.asarray([i for i in range(len(label)) if i not in used], dtype=np.int64)
        rng = np.random.default_rng(seed + 991)
        rest = rest[rng.permutation(len(rest))]
        selected.extend(rest[: n_total - len(selected)].tolist())
    selected = np.asarray(selected[:n_total], dtype=np.int64)
    return subject[selected], start[selected], label[selected]


def _stratified_rows(rows_by_group, n_total, seed):
    keys = sorted(rows_by_group)
    available = sum(len(v) for v in rows_by_group.values())
    n_total = min(int(n_total), available)
    base = n_total // max(len(keys), 1)
    rem = n_total % max(len(keys), 1)
    selected = []
    leftovers = []
    for gi, key in enumerate(keys):
        rows = list(rows_by_group[key])
        rng = np.random.default_rng((hash64(seed + key[0] * 10007 + key[1] * 101) & 0xFFFFFFFF))
        if rows:
            rows = [rows[i] for i in rng.permutation(len(rows))]
        q = base + (1 if gi < rem else 0)
        selected.extend(rows[: min(q, len(rows))])
        leftovers.extend(rows[min(q, len(rows)) :])
    if len(selected) < n_total and leftovers:
        rng = np.random.default_rng(seed + 19937)
        leftovers = [leftovers[i] for i in rng.permutation(len(leftovers))]
        selected.extend(leftovers[: n_total - len(selected)])
    return selected[:n_total]


def build_heldout_manifest(
    path, subject, start, label, store, win, holdout, min_valid, n_total, seed
):
    groups = defaultdict(list)
    for i, (sid, st, lab) in enumerate(zip(subject, start, label)):
        sid = int(sid)
        st = int(st)
        lab = int(lab)
        _, _, valid = store.open_subject(sid)
        good = valid_locations(np.asarray(valid[st : st + win]), min_valid).tolist()
        tl = int(holdout[lab][0])
        if tl not in good:
            continue
        srcs = [x for x in good if x != tl and x not in holdout[lab]]
        if not srcs:
            continue
        h = hash64(seed + i * 104729 + sid * 1009 + lab * 97)
        sl = int(srcs[h % len(srcs)])
        groups[(sid, lab)].append((sid, st, lab, sl, tl))
    rows = _stratified_rows(groups, n_total, seed)
    if not rows:
        raise RuntimeError(f"No valid heldout rows for {path}")
    arr = np.asarray(rows, dtype=np.int64)
    np.savez(
        path,
        subject=arr[:, 0].astype(np.uint8),
        start=arr[:, 1].astype(np.int32),
        label=arr[:, 2].astype(np.uint8),
        src_loc=arr[:, 3].astype(np.uint8),
        tgt_loc=arr[:, 4].astype(np.uint8),
    )
    return {"n": len(rows), "n_strata": len(groups)}


def build_cache(raw, cache):
    """Cache the 30 source CSVs with the recovered channel order and validity mask."""
    from filelock import FileLock

    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / ".cache.lock", timeout=0):
        subjects = {}
        for sid in range(1, 31):
            csv = raw / f"P{sid:02d}.csv"
            subjects[f"P{sid:02d}"] = cache_subject(csv, sid, cache, {"csv_chunksize": 100000})
        save_json(
            cache / "cache_manifest.json",
            {
                "body_parts": BODY_PARTS,
                "activities": ACTIVITY_NAMES,
                "subjects": subjects,
                "source_total_rows": sum(row["n_rows"] for row in subjects.values()),
            },
        )


def build_fold(cache, bundle, fold, protocol, map_path=None):
    """Build fixed indices, split and preprocessing records for one fold."""
    import tempfile
    from shutil import copyfile

    if bundle.exists():
        raise FileExistsError(f"Use a new fold directory: {bundle}")
    subjects = np.arange(1, 31)
    train_val, test = list(KFold(5, shuffle=True, random_state=42).split(subjects))[fold]
    perm = np.random.default_rng(42 + fold).permutation(subjects[train_val])
    split = {
        "fold": fold,
        "train_subjects": perm[4:].tolist(),
        "val_subjects": perm[:4].tolist(),
        "test_subjects": subjects[test].tolist(),
        "split_seed": 42,
    }
    sites = np.random.default_rng(2026).choice(N_LOCATIONS, size=N_ACTIVITIES, replace=False)
    default_map = {
        "window_samples": 120,
        "stride_samples": 60,
        "seed": 2026,
        "activity_to_locations": {a + 1: [int(s)] for a, s in enumerate(sites)},
    }
    store = MemmapStore(cache)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bundle.parent) as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        map_file = root / "holdout_map.json"
        if map_path is None:
            save_json(map_file, default_map)
        else:
            copyfile(map_path, map_file)
        holdout = {a: sorted(s) for a, s in read_holdout(map_file).items()}
        if set(holdout) != set(range(1, 13)) or any(len(s) != 1 for s in holdout.values()):
            raise ValueError("Fold preparation expects one held site for each activity")
        save_json(root / "split_manifest.json", split)
        seed = 42 + fold
        blind = protocol == "blind"
        normalization = fit_normalization(
            store, split["train_subjects"], holdout, seed=seed + 77, exclude_held=blind
        )
        normalization["holdout_sha256"] = digest(map_file)
        save_json(root / "normalization.json", normalization)
        for name in ("train", "val", "test"):
            rows = enumerate_windows(split[f"{name}_subjects"], store, 120, 60)
            if name in ("train", "val"):
                observed = filter_index(*rows, store, 120, holdout, 0.98, "pair")
                if name == "train":
                    save_index(root / "index_train.npz", *observed)
                else:
                    seen = sample_index_stratified(*observed, 4096, seed + 3001)
                    save_index(root / "index_val_seen.npz", *seen)
            if name == "test" or (name == "val" and not blind):
                count = 2048 if name == "test" else 512
                offset = 5001 if name == "test" else 4001
                build_heldout_manifest(
                    root / f"{name}_holdout_manifest.npz",
                    *rows,
                    store,
                    120,
                    holdout,
                    0.98,
                    count,
                    seed + offset,
                )
        validate_bundle(root, fold, require_held_val=not blind, blind=blind)
        root.rename(bundle)
