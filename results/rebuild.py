"""Rebuild aggregate tables from the paired report ZIP or its extracted directory."""

import argparse
import gzip
import io
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


@contextmanager
def report_reader(path):
    if path.is_dir():
        root = path if (path / "reproduction.csv").is_file() else path / "R1_paired"
        yield lambda name: (root / name).read_bytes()
        return
    with zipfile.ZipFile(path) as archive:
        known = set(archive.namelist())
        for name in known:
            p = PurePosixPath(name.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
                raise ValueError("Unsafe report member")
        if archive.testzip() is not None:
            raise ValueError("Corrupt report archive")
        yield lambda name: archive.read(name if name in known else "R1_paired/" + name)


def read_csv(read, name):
    data = read(name)
    return pd.read_csv(io.BytesIO(gzip.decompress(data) if name.endswith(".gz") else data))


def pooled(rows, label):
    direct, ref = rows[["Direct_nrmse", "Ref16_nrmse"]].mean()
    return {
        "protocol": label,
        "participants": rows.subject.nunique(),
        "windows": len(rows),
        "Direct_nrmse": direct,
        "DiffusionRef16_nrmse": ref,
        "relative_reduction_pct": 100 * (direct - ref) / direct,
    }


def paired(rows, reference, comparator, seed=20456):
    valid = rows.dropna(subset=[reference, comparator])
    person = valid.groupby("subject")[[comparator, reference]].mean()
    delta = (person[comparator] - person[reference]).to_numpy()
    if len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("Insufficient valid paired participant means")
    picks = np.random.default_rng(seed).integers(len(delta), size=(10000, len(delta)))
    lo, hi = np.quantile(delta[picks].mean(axis=1), [0.025, 0.975])
    return {
        "participants": len(delta),
        "windows": len(valid),
        "comparator_mean": person[comparator].mean(),
        "reference_mean": person[reference].mean(),
        "comparator_minus_reference": delta.mean(),
        "lo95": lo,
        "hi95": hi,
        "positive_participants": (delta > 0).sum(),
        "positive_windows": (valid[comparator] > valid[reference]).sum(),
    }


def rebuild(read):
    reproduction = read_csv(read, "reproduction.csv").set_index("fold")
    if set(reproduction.index) != set(range(5)) or not reproduction.index.is_unique:
        raise ValueError("Expected five completed folds")
    raw = []
    for fold in sorted(reproduction.index):
        rows = read_csv(read, f"rows_F{fold}.csv.gz")
        columns = ["Direct_nrmse", "Ref16_nrmse", "fixed_nrmse"]
        if (
            set(rows.fold) != {fold}
            or not rows["index"].is_unique
            or len(rows) != 2048
            or rows.subject.nunique() != 6
            or not np.isfinite(rows[columns]).all().all()
        ):
            raise ValueError(f"Incomplete or unpaired fold {fold}")
        if not np.allclose(
            rows[columns].mean(), reproduction.loc[fold, columns], atol=3e-8, rtol=0
        ):
            raise ValueError(f"Fold {fold} pooled metrics disagree with reproduction.csv")
        raw.append(rows)
    rows = pd.concat(raw, ignore_index=True)
    if rows.subject.nunique() != 30:
        raise ValueError("Participants overlap between held folds")
    historical = read_csv(read, "historical/paired_windows.csv.gz")
    key = ["fold", "index", "subject", "start", "activity", "src", "tgt"]
    for column in key:
        if (
            not rows.sort_values(key)[column]
            .reset_index(drop=True)
            .equals(historical.sort_values(key)[column].reset_index(drop=True))
        ):
            raise ValueError(f"Historical comparison has a different row set ({column})")
    metrics = []
    for col in historical.columns:
        if col.startswith("Direct_"):
            metric = col.removeprefix("Direct_")
            ref = f"Ref16_{metric}"
            if ref in historical:
                metrics.append({"metric": metric, **paired(historical, ref, col)})
    reported = read_csv(read, "historical/paired_metrics.csv").set_index("metric")
    for row in metrics:
        a = row["comparator_minus_reference"], row["lo95"], row["hi95"]
        b = reported.loc[row["metric"], ["Direct_minus_Ref16", "lo95", "hi95"]].to_numpy(float)
        if not np.allclose(a, b, rtol=0, atol=1e-12):
            raise ValueError("Participant bootstrap disagrees with the original paired report")
    comparators = [
        "Direct_nrmse",
        "Ref4_nrmse",
        "ArchivedDetRef_nrmse",
        "ArchivedFlow8_nrmse",
        "fixed_nrmse",
        "random_nrmse",
        "multi_mean_nrmse",
    ]
    control = []
    for method in ("Direct", "Ref16"):
        control.append(
            {"method": method, **paired(historical, f"{method}_nrmse", f"shuffled_{method}")}
        )
    hardware = json.loads(read("hardware.json"))
    cost = read_csv(read, "cost.csv")
    cost["device_model"] = np.where(cost.device.eq("cpu"), hardware["cpu"], hardware["gpu"])
    return {
        "reconstruction.csv": pd.DataFrame(
            [
                pooled(rows, "Original five folds"),
                pooled(pd.concat(raw[:2], ignore_index=True), "Original folds 0 and 1"),
            ]
        ),
        "paired_waveforms.csv": pd.DataFrame(metrics),
        "paired_comparators.csv": pd.DataFrame(
            [{"comparator": col, **paired(historical, "Ref16_nrmse", col)} for col in comparators]
        ),
        "shuffle_control.csv": pd.DataFrame(control),
        "latency.csv": cost,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    with report_reader(args.paired) as read:
        tables = rebuild(read)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / name, index=False, float_format="%.12g", lineterminator="\n")
        print(name, len(table))


if __name__ == "__main__":
    main()
