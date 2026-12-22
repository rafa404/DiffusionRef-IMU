"""Single-device, fold-local training with update-boundary checkpoints."""

import math
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .baselines import (
    DeterministicResidualRefinerUNet1D,
    deterministic_refiner_training_loss,
    guided_residual_training_loss,
    spectral_logpower_mse_torch,
)
from .data import HeldoutManifestDataset, PairWindowDataset, load_json
from .diffusion import cosine_alpha_bar, diffusion_training_loss
from .ema import EMA
from .metrics import nrmse
from .models import DirectUNet, ResidualUNet, direct_forward, freeze_guide, load_model
from .protocol import digest, save_json, validate_bundle


def datasets(bundle, cache, fold):
    args = (cache, bundle / "normalization.json", bundle / "holdout_map.json")
    seed = 42 + fold
    return (
        PairWindowDataset(bundle / "index_train.npz", *args, seed=seed + 101),
        PairWindowDataset(bundle / "index_val_seen.npz", *args, seed=seed + 1, dynamic_pairs=False),
        HeldoutManifestDataset(bundle / "test_holdout_manifest.npz", *args),
    )


def model_args(config):
    return {key: config[key] for key in ("base", "cond_dim", "dropout")}


def check_endpoint(state, file, bundle_id, fold, declared_hash, *, blind=False):
    identity = state.get("identity")
    if identity is not None:
        if (
            identity["fold"] != fold
            or any(identity["files"].get(k) != v for k, v in bundle_id.items())
            or (blind and identity["config"]["protocol"] != "blind")
        ):
            raise ValueError("Checkpoint fold, protocol or preprocessing mismatch")
        return
    archived_fold = state.get("config", {}).get("fold")
    if archived_fold is not None and int(archived_fold) != fold:
        raise ValueError("Archived checkpoint fold mismatch")
    if blind or not declared_hash or digest(file) != declared_hash:
        raise ValueError("An imported checkpoint requires a verified SHA-256 and original protocol")


def load_guide(args, config, files):
    if args.guide is None:
        raise ValueError("--guide is required for refinement")
    guide = DirectUNet(**model_args(config)).to(args.device)
    state = load_model(guide, args.guide, args.device)
    check_endpoint(
        state, args.guide, files, args.fold, args.guide_sha256, blind=config["protocol"] == "blind"
    )
    if "identity" in state and state["identity"]["stage"] != "direct":
        raise ValueError("Expected a Direct checkpoint")
    return freeze_guide(guide)


def move(batch, device):
    return tuple(batch[key].to(device) for key in ("src", "tgt", "activity", "src_loc", "tgt_loc"))


def save_torch(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(value, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def capture_rng(device):
    algo, values, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algo, values.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    algo, values, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((algo, np.array(values, dtype=np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def objective(stage, model, guide, data, config, schedule, generator=None):
    src, tgt, a, s, t = data
    if stage == "direct":
        pred = direct_forward(model, src, a, s, t)
        return (
            F.mse_loss(pred, tgt)
            + config.get("direct_l1", 0.1) * F.l1_loss(pred, tgt)
            + config.get("direct_spectral", 0.02) * spectral_logpower_mse_torch(pred, tgt)
        )
    if stage == "deterministic":
        return deterministic_refiner_training_loss(model, guide, *data)[0]
    if stage == "compflow":
        return guided_residual_training_loss(model, guide, *data)[0]
    return diffusion_training_loss(
        model,
        guide,
        *data,
        schedule,
        generator=generator,
        lambda_endpoint_mse=config["endpoint_mse"],
        lambda_endpoint_l1=config["endpoint_l1"],
        lambda_derivative=config["derivative"],
    )[0]


@torch.no_grad()
def validation(stage, model, guide, ds, config, schedule, device, fold):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(42 + fold + 707070)
    total = 0.0
    loader = DataLoader(ds, batch_size=64, generator=torch.Generator().manual_seed(1))
    for batch in loader:
        data = move(batch, device)
        if stage == "direct":
            src, tgt, a, s, t = data
            score = nrmse(direct_forward(model, src, a, s, t), tgt).mean()
        else:
            score = objective(stage, model, guide, data, config, schedule, generator)
        total += float(score) * len(data[0])
    return total / len(ds)


def train(args):
    config = load_json(args.config)
    if config["protocol"] not in ("original", "blind"):
        raise ValueError("Unknown protocol")
    if config["select"] not in ("final", "seen", "held"):
        raise ValueError("Unknown selection policy")
    if config["select"] == "held" and args.stage != "direct":
        raise ValueError("Held validation is available only for historical Direct")
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(args.out / ".training.lock", timeout=0):
        return run(args, config)


def run(args, config):
    device = torch.device(args.device)
    seed = 42 + args.fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_ds, val_ds, _ = datasets(args.bundle, args.cache, args.fold)
    held_val = config["select"] == "held"
    files = validate_bundle(
        args.bundle, args.fold, require_held_val=held_val, blind=config["protocol"] == "blind"
    )
    if held_val:
        val_ds = HeldoutManifestDataset(
            args.bundle / "val_holdout_manifest.npz",
            args.cache,
            args.bundle / "normalization.json",
            args.bundle / "holdout_map.json",
        )
    stage = args.stage
    guide = load_guide(args, config, files) if stage != "direct" else None
    identity = {
        "fold": args.fold,
        "stage": stage,
        "config": config,
        "files": files,
        "guide_sha256": digest(args.guide) if guide is not None else None,
        "cache_sha256": digest(args.cache / "cache_manifest.json"),
        "device": device.type,
    }
    net_class = {
        "direct": DirectUNet,
        "refiner": ResidualUNet,
        "deterministic": DeterministicResidualRefinerUNet1D,
        "compflow": ResidualUNet,
    }[stage]
    model = net_class(**model_args(config)).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    steps = config["steps"]
    if (
        min(
            steps,
            config["val_every"],
            config["checkpoint_every"],
            config["micro_batch"],
            config["accumulate"],
            config["max_epochs"],
        )
        < 1
    ):
        raise ValueError("Step, batch, interval and epoch settings must be positive")
    if args.stop_after is not None and not 1 <= args.stop_after <= steps:
        raise ValueError("--stop-after must lie inside the update budget")
    ratio = config["min_lr_ratio"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: ratio + (1 - ratio) * (1 + math.cos(math.pi * step / steps)) / 2
    )
    amp = config["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = EMA(model, config["ema_decay"])
    schedule = cosine_alpha_bar(config.get("diffusion_steps", 1000), device)
    last, best, final = (args.out / file for file in ("last.pt", "best.pt", "final.pt"))
    update, epoch, cursor, best_score, history = 0, 0, 0, None, []
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resume identity mismatch (fold, data, guide, device or settings)")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        ema.load_state_dict(state["ema"], device)
        update, epoch, cursor = (state[key] for key in ("update", "epoch", "cursor"))
        best_score, history = state["best_score"], state["history"]
        restore_rng(state["rng"], device)
        if update == steps and final.exists():
            endpoint = torch.load(final, map_location="cpu", weights_only=True)
            if endpoint["identity"] != identity or endpoint["update"] != steps:
                raise ValueError("Finished checkpoint identity mismatch")
            print(f"Fold {args.fold} already complete at update {update}")
            return final

    def checkpoint(epoch_index, batch_cursor):
        save_torch(
            last,
            {
                "identity": identity,
                "update": update,
                "epoch": epoch_index,
                "cursor": batch_cursor,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict(),
                "ema": ema.state_dict(),
                "rng": capture_rng(device),
                "best_score": best_score,
                "history": history,
            },
        )
        save_json(args.out / "validation.json", history)

    batch_size, accum = config["micro_batch"], config["accumulate"]
    usable = (len(train_ds) // (batch_size * accum)) * (batch_size * accum)
    if not usable:
        raise ValueError("Training index has fewer windows than one effective batch")
    limit = args.stop_after or steps
    if update >= limit and update < steps:
        return last
    while update < limit and epoch < config["max_epochs"]:
        train_ds.set_epoch(epoch)
        epoch_seed = seed + epoch * 100003
        if cursor == 0:
            random.seed(epoch_seed)
            np.random.seed(epoch_seed)
            torch.manual_seed(epoch_seed)
        order = torch.randperm(
            len(train_ds), generator=torch.Generator().manual_seed(epoch_seed + 17)
        )
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=order[cursor:usable].tolist(),
            generator=torch.Generator().manual_seed(epoch_seed + 17),
        )
        model.train()
        for i, batch in enumerate(loader, 1):
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = objective(stage, model, guide, move(batch, device), config, schedule)
            scaler.scale(loss / accum).backward()
            cursor += batch_size
            if i % accum:
                continue
            scale = scaler.get_scale()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["grad_clip"], error_if_nonfinite=not amp
            )
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() < scale:
                continue
            update += 1
            sched.step()
            ema.update(model)
            if update % config["val_every"] == 0 or update == steps:
                score = validation(stage, model, guide, val_ds, config, schedule, device, args.fold)
                if not math.isfinite(score):
                    raise ValueError("Non-finite validation objective")
                history.append({"update": update, "validation": score})
                if best_score is None or score < best_score:
                    best_score = score
                    save_torch(
                        best,
                        {
                            "identity": identity,
                            "update": update,
                            "model": model.state_dict(),
                            "ema": ema.state_dict(),
                        },
                    )
                print(
                    f"Fold {args.fold} update {update}/{steps} validation {score:.6g}", flush=True
                )
                model.train()
            if update % config["checkpoint_every"] == 0 or update == limit:
                checkpoint(epoch, cursor)
            if update == limit:
                break
        if update < limit:
            epoch, cursor = epoch + 1, 0
            checkpoint(epoch, cursor)
    if update != limit:
        raise RuntimeError(f"Epoch budget exhausted at {update}/{limit} successful updates")
    if update != steps:
        return last
    if config["select"] == "final":
        ema.copy_to(model)
        selected_update = update
    else:
        selected_update = load_model(model, best, device)["update"]
    save_torch(
        final,
        {
            "identity": identity,
            "update": update,
            "selected_update": selected_update,
            "model": model.state_dict(),
        },
    )
    return final
