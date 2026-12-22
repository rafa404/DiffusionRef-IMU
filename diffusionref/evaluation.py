"""Paired inference on a fixed held-fold manifest."""

import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from .activity import HARResNet1D
from .baselines import (
    DeterministicResidualRefinerUNet1D,
    deterministic_refiner_translate,
    heun_guided_residual_translate,
)
from .data import ACTIVITY_NAMES, BODY_PARTS, load_json
from .diffusion import cosine_alpha_bar, ddim_refine
from .metrics import nrmse, wave
from .models import ResidualUNet, direct_guide_predict, load_model
from .protocol import digest, save_json, validate_bundle
from .training import check_endpoint, datasets, load_guide, model_args, move


def shuffle_donors(ds, fold):
    """Match within activity and source site, excluding overlapping same-person windows."""
    data = pd.DataFrame(
        {
            "subject": ds.subject,
            "start": ds.start.astype("int64"),
            "site": ds.src_loc,
            "activity": ds.label,
        }
    )
    rng = np.random.default_rng(8013 + fold)
    donors = np.full(len(ds), -1, dtype=int)
    for _, group in data.groupby(["activity", "site"]):
        indices = group.index.to_numpy()
        subjects = group.subject.to_numpy()
        starts = group.start.to_numpy()
        allowed = (subjects[:, None] != subjects[None, :]) | (
            np.abs(starts[:, None] - starts[None, :]) >= ds.win
        )
        row, col = linear_sum_assignment(rng.random(allowed.shape) + 1e6 * (~allowed))
        if allowed[row, col].all():
            donors[indices[row]] = indices[col]
    return donors


def raw_target(ds, indices):
    rows = []
    for index in indices:
        start = int(ds.start[index])
        site = int(ds.tgt_loc[index])
        signals, _, valid = ds.store.open_subject(ds.subject[index])
        seq = slice(start, start + ds.win)
        row = signals[seq, site].T.copy()
        row[:, valid[seq, site] == 0] = np.nan
        rows.append(row)
    return np.stack(rows)


@torch.inference_mode()
def evaluate(args):
    config = load_json(args.config)
    blind = config["protocol"] == "blind"
    files = validate_bundle(args.bundle, args.fold, blind=blind)
    guide = load_guide(args, config, files)
    refiner = ResidualUNet(**model_args(config)).to(args.device).eval()
    state = load_model(refiner, args.refiner, args.device)
    check_endpoint(state, args.refiner, files, args.fold, args.refiner_sha256, blind=blind)
    identity = state.get("identity")
    if identity and (
        identity["stage"] != "refiner"
        or identity["guide_sha256"] != digest(args.guide)
        or identity["config"].get("diffusion_steps", 1000) != config.get("diffusion_steps", 1000)
    ):
        raise ValueError("Refiner stage, guide or schedule mismatch")
    if not identity and state.get("global_step") != 50000:
        raise ValueError("Expected the original fixed-budget final refiner")
    schedule = cosine_alpha_bar(config.get("diffusion_steps", 1000), args.device)
    _, _, test = datasets(args.bundle, args.cache, args.fold)
    donors = shuffle_donors(test, args.fold) if args.shuffle_control else None
    har = None
    if args.activity_checkpoint:
        har = HARResNet1D().to(args.device).eval()
        har.load_state_dict(
            torch.load(args.activity_checkpoint, weights_only=True, map_location=args.device)
        )
    controls = {}
    for path, key, cls, predict in (
        (
            args.deterministic,
            "DetRef",
            DeterministicResidualRefinerUNet1D,
            deterministic_refiner_translate,
        ),
        (args.compflow, "CompFlow8", ResidualUNet, heun_guided_residual_translate),
    ):
        if path is None:
            continue
        model = cls(**model_args(config)).to(args.device).eval()
        control = load_model(model, path, args.device)
        check_endpoint(control, path, files, args.fold, None, blind=blind)
        stage = "deterministic" if key == "DetRef" else "compflow"
        if (
            control["identity"]["guide_sha256"] != digest(args.guide)
            or control["identity"]["stage"] != stage
        ):
            raise ValueError("Comparator guide or stage mismatch")
        controls[key] = model, predict
    if (
        args.batch_size < 1
        or args.noise_draws < 0
        or not all(1 <= k <= len(schedule) for k in args.steps)
    ):
        raise ValueError("Invalid batch, DDIM step or draw count")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for batch in DataLoader(test, batch_size=args.batch_size):
        src, tgt, activity, source, target = move(batch, args.device)
        indices = batch["index"].numpy()
        for site in (source, target):
            if (site < 0).any() or (site >= len(BODY_PARTS)).any():
                raise ValueError("Invalid physical site")
        raw = raw_target(test, indices)
        sites = target.cpu().numpy()
        lo, hi = test.low[sites, :, None], test.high[sites, :, None]
        normalized = tgt.cpu().numpy()
        fields = {
            "fold": args.fold,
            "index": indices,
            "subject": batch["subject"].numpy(),
            "activity": [ACTIVITY_NAMES[i] for i in batch["activity"].tolist()],
            "source_site": [BODY_PARTS[i] for i in source.tolist()],
            "target_site": [BODY_PARTS[i] for i in target.tolist()],
        }

        def refine(x, a, s, t, *, steps=16, initial="zero", noise_seed=700001):
            return ddim_refine(
                refiner,
                guide,
                x,
                a,
                s,
                t,
                schedule,
                steps=steps,
                initial=initial,
                sample_ids=batch["index"],
                noise_seed=noise_seed,
            )[0]

        predictions = {"Direct": direct_guide_predict(guide, src, activity, source, target)}
        for steps in args.steps:
            predictions[f"Ref{steps}"] = refine(src, activity, source, target, steps=steps)
        for key, (model, predict) in controls.items():
            kwargs = {"steps": 8} if key == "CompFlow8" else {}
            predictions[key] = predict(model, guide, src, activity, source, target, **kwargs)
        for key, prediction in predictions.items():
            values = prediction.float().cpu().numpy()
            for metric, scores in wave(
                values, normalized, lo + (values + 1) * 0.5 * (hi - lo), raw
            ).items():
                fields[f"{key}_{metric}"] = scores
        if har is not None:
            guess = har(src, source).argmax(1) + 1
            fields["activity_correct"] = (guess == activity).cpu().numpy()
            fields["Direct_pred_nrmse"] = (
                nrmse(direct_guide_predict(guide, src, guess, source, target), tgt).cpu().numpy()
            )
            for steps in args.steps:
                fields[f"Ref{steps}_pred_nrmse"] = (
                    nrmse(refine(src, guess, source, target, steps=steps), tgt).cpu().numpy()
                )
        if donors is not None:
            use = donors[indices] >= 0
            values = {name: np.full(len(indices), np.nan) for name in ("Direct", "Ref16")}
            if use.any():
                donor_src = torch.stack([test[i]["src"] for i in donors[indices][use]]).to(
                    args.device
                )
                a, s, t, y = [x[use] for x in (activity, source, target, tgt)]
                values["Direct"][use] = nrmse(
                    direct_guide_predict(guide, donor_src, a, s, t), y
                ).cpu()
                values["Ref16"][use] = nrmse(refine(donor_src, a, s, t), y).cpu()
            fields.update({f"{key}_shuffled_nrmse": val for key, val in values.items()})
        if args.noise_draws:
            fixed = refine(src, activity, source, target, initial="fixed_noise")
            draws = torch.stack(
                [
                    refine(
                        src,
                        activity,
                        source,
                        target,
                        initial="fixed_noise",
                        noise_seed=62000013 + args.fold * 100003 + q * 997,
                    )
                    for q in range(args.noise_draws)
                ]
            )
            fields["fixed_nrmse"] = nrmse(fixed, tgt).cpu().numpy()
            fields["random_nrmse"] = nrmse(draws[0], tgt).cpu().numpy()
            fields["multi_mean_nrmse"] = nrmse(draws.mean(0), tgt).cpu().numpy()
            if args.noise_draws > 1:
                fields["mean_pointwise_sd"] = draws.std(0).mean((1, 2)).cpu().numpy()
        rows.append(pd.DataFrame(fields))
    data = pd.concat(rows, ignore_index=True)
    data.to_csv(args.out / "paired_private.csv", index=False)
    scores = data.filter(regex=r"_nrmse$").mean().dropna()
    save_json(
        args.out / "summary.json",
        {
            "windows": len(data),
            "participants": data.subject.nunique(),
            "window_means": scores.to_dict(),
        },
    )


@torch.inference_mode()
def latency(predict, device="cpu", warmup=20, repeats=100):
    """Time one callable using the paired worker's synchronization and quartiles."""
    device = torch.device(device)
    if repeats < 1 or warmup < 0:
        raise ValueError("Invalid latency repetition count")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        predict()
    sync()
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        predict()
        sync()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    q1, median, q3 = np.percentile(elapsed, [25, 50, 75])
    return {"median_ms": float(median), "q1_ms": float(q1), "q3_ms": float(q3)}
