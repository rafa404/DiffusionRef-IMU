"""Array adapter for external diagnostics with explicit site and scale settings."""

import numpy as np
import torch
from scipy.signal import resample_poly

from .data import BODY_PARTS, normalize_np

GROUVEL = {
    "HE": "Head",
    "LF": "LeftFoot",
    "RF": "RightFoot",
    "LA": "LeftForeArm",
    "RA": "RightForeArm",
    "LT": "LeftThigh",
    "RT": "RightThigh",
    "SA": "LowerBack",
    "TR": "UpperBack",
}
SALDANA = {"chest": "UpperBack", "left_knee": "LeftShank", "right_hand": "RightWrist"}


def prepare_pair(waveforms, sites, source, target, rate, low, high, *, dataset, scale="stored"):
    """Return normalized source, bounded and unbounded target, and physical IDs."""
    if dataset not in ("grouvel", "saldana"):
        raise ValueError("Unknown external dataset")
    if scale not in ("stored", "g-deg-per-second"):
        raise ValueError("Unknown external scale")
    if not isinstance(rate, int) or rate < 1 or source == target or len(sites) != len(set(sites)):
        raise ValueError("Invalid rate or site schema")
    waveforms = np.asarray(waveforms, dtype=np.float32)
    if waveforms.shape != (2 * rate, len(sites), 6) or not np.isfinite(waveforms).all():
        raise ValueError("Expected a finite, two-second (time, sites, six channels) array")
    mapping = GROUVEL if dataset == "grouvel" else SALDANA
    src_id = BODY_PARTS.index(mapping[source])
    tgt_id = BODY_PARTS.index(mapping[target])
    v = resample_poly(waveforms[:, [sites.index(source), sites.index(target)]], 60, rate, axis=0)
    if scale == "g-deg-per-second":
        v[..., :3] *= 9.80665
        v[..., 3:] *= np.pi / 180
    a, b = v.transpose(1, 2, 0)
    bounded = normalize_np(b, tgt_id, low, high)
    unbounded = (
        2 * (b - low[tgt_id, :, None]) / np.maximum((high[tgt_id] - low[tgt_id])[:, None], 1e-6) - 1
    )
    return normalize_np(a, src_id, low, high), bounded, unbounded, src_id, tgt_id


@torch.inference_mode()
def evaluate_external(args):
    """Evaluate explicitly paired, preprocessed windows for one external dataset."""
    import csv

    import pandas as pd

    from .data import load_json, load_norm_stats
    from .diffusion import cosine_alpha_bar, ddim_refine
    from .metrics import nrmse
    from .models import ResidualUNet, load_model
    from .protocol import digest, save_json, validate_bundle
    from .training import check_endpoint, load_guide, model_args

    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    config = load_json(args.config)
    external = load_json(args.external_config)
    spec = external[args.dataset]
    files = validate_bundle(args.bundle, args.fold, blind=config["protocol"] == "blind")
    guide = load_guide(args, config, files)
    net = ResidualUNet(**model_args(config)).to(args.device).eval()
    state = load_model(net, args.refiner, args.device)
    check_endpoint(
        state,
        args.refiner,
        files,
        args.fold,
        args.refiner_sha256,
        blind=config["protocol"] == "blind",
    )
    identity = state.get("identity")
    num_steps = config.get("diffusion_steps", 1000)
    if identity:
        if (
            identity["stage"] != "refiner"
            or identity["guide_sha256"] != digest(args.guide)
            or identity["config"].get("diffusion_steps", 1000) != num_steps
        ):
            raise ValueError("Refiner stage, guide or schedule mismatch")
    elif state.get("global_step") != 50000:
        raise ValueError("Expected the original fixed-budget final refiner")
    schedule = cosine_alpha_bar(num_steps, args.device)
    low, high = load_norm_stats(args.bundle)
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError("No external windows in the manifest")
    if len({(r["file"], r["subject"], r["src"], r["tgt"], r["activity"]) for r in records}) != len(
        records
    ):
        raise ValueError("Duplicate external manifest rows")
    scores = []
    for start in range(0, len(records), args.batch_size):
        group = records[start : start + args.batch_size]
        rows = []
        for r in group:
            with np.load(args.manifest.parent / r["file"], allow_pickle=False) as loaded:
                rows.append(
                    prepare_pair(
                        loaded["x"],
                        loaded["sites"].tolist(),
                        r["src"],
                        r["tgt"],
                        spec["native_rate_hz"],
                        low,
                        high,
                        dataset=args.dataset,
                        scale=args.scale,
                    )
                )
        source, bounded, unbounded, src_id, tgt_id = [
            torch.as_tensor(np.stack(v), device=args.device) for v in zip(*rows, strict=True)
        ]
        labels = torch.as_tensor(
            [spec["activities"][r["activity"]] for r in group], device=args.device
        )
        ref, direct = ddim_refine(
            net,
            guide,
            source,
            labels,
            src_id,
            tgt_id,
            schedule,
            steps=external["primary_ddim_steps"],
        )
        vals = [nrmse(p, y).cpu().tolist() for y in (bounded, unbounded) for p in (direct, ref)]
        for rec, (d, r, du, ru) in zip(group, zip(*vals, strict=True), strict=True):
            scores.append(
                {
                    "subject": rec["subject"],
                    "source": rec["src"],
                    "target": rec["tgt"],
                    "Direct_bounded_nrmse": d,
                    "Ref16_bounded_nrmse": r,
                    "Direct_unbounded_nrmse": du,
                    "Ref16_unbounded_nrmse": ru,
                }
            )
    frame = pd.DataFrame(scores)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "external_private.csv", index=False)
    save_json(
        args.out / "external_summary.json",
        {
            "dataset": args.dataset,
            "scale": args.scale,
            "fold": args.fold,
            "windows": len(frame),
            "participants": frame.subject.nunique(),
            "window_means": frame.select_dtypes(include="number").mean().to_dict(),
        },
    )
