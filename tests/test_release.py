import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from diffusionref.diffusion import (
    cosine_alpha_bar,
    ddim_refine,
    q_sample,
    v_target,
    x0_eps_from_v,
)
from diffusionref.external import GROUVEL, prepare_pair
from diffusionref.metrics import bootstrap_mean, nrmse
from diffusionref.models import DirectUNet, ResidualUNet, freeze_guide
from diffusionref.protocol import digest, fit_normalization, save_json, validate_bundle
from diffusionref.training import datasets, train


@pytest.fixture(autouse=True, scope="module")
def one_thread():
    torch.set_num_threads(1)


def test_model_and_batch_size():
    torch.manual_seed(2)
    direct = freeze_guide(DirectUNet(8, 32))
    model = ResidualUNet(8, 32).eval()
    with torch.no_grad():
        model.out.weight.normal_(std=0.01)
    x = torch.randn(3, 6, 120)
    a, s, t = (torch.tensor(v) for v in ([1, 5, 12], [1, 2, 3], [10, 11, 12]))
    schedule = cosine_alpha_bar(1000)
    full, guide = ddim_refine(model, direct, x, a, s, t, schedule)
    assert guide.shape == full.shape == x.shape and torch.isfinite(full).all()
    for mode in ("zero", "fixed_noise"):
        ids = torch.tensor([5, 9, 17])
        whole, _ = ddim_refine(
            model, direct, x, a, s, t, schedule, steps=4, initial=mode, sample_ids=ids
        )
        single, _ = ddim_refine(
            model,
            direct,
            x[2:],
            a[2:],
            s[2:],
            t[2:],
            schedule,
            steps=4,
            initial=mode,
            sample_ids=ids[2:],
        )
        torch.testing.assert_close(whole[2:], single, rtol=2e-5, atol=2e-5)


def test_velocity_identity():
    torch.manual_seed(4)
    r, noise, guide, perturbation = torch.randn(4, 2, 6, 120, dtype=torch.float64)
    time = cosine_alpha_bar(1000, dtype=torch.float64)[301].expand(len(r))
    state = q_sample(r, time, noise)
    true = v_target(r, noise, time)
    proposed = true + perturbation
    recon, eps = x0_eps_from_v(state, proposed, time)
    actual = ((guide + recon) - (guide + r)).square().mean()
    expected = (proposed - true).square().mean() * (1 - time[0])
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(x0_eps_from_v(state, true, time)[1], noise)


def test_paired_metric_sign():
    actual = nrmse(torch.ones(2, 6, 120), torch.zeros(2, 6, 120))
    assert actual.tolist() == [0.5, 0.5]
    delta = np.array([0.2, 0.3, 0.4])
    lo, hi = bootstrap_mean(delta)
    neg_lo, neg_hi = bootstrap_mean(-delta)
    assert lo > 0
    assert np.allclose([neg_lo, neg_hi], [-hi, -lo])


def test_corrected_external_mapping_and_scale():
    assert [GROUVEL[site] for site in ("LF", "RF", "LA", "RA")] == [
        "LeftFoot",
        "RightFoot",
        "LeftForeArm",
        "RightForeArm",
    ]
    values = np.ones((256, 2, 6), np.float32)
    low, high = np.full((17, 6), -1, np.float32), np.ones((17, 6), np.float32)
    _, bounded, unbounded, source, target = prepare_pair(
        values,
        ["LF", "RA"],
        "LF",
        "RA",
        128,
        low,
        high,
        dataset="grouvel",
        scale="g-deg-per-second",
    )
    assert (source, target) == (6, 11)
    assert bounded.shape == unbounded.shape == (6, 120)
    np.testing.assert_allclose(unbounded[:3, 60], 9.80665, rtol=0.01)
    np.testing.assert_allclose(unbounded[3:, 60], np.pi / 180, rtol=0.01)
    assert bounded[:3].max() == 1 and unbounded[:3].max() > 1


def test_normalization_excludes_held_values_and_other_splits():
    class Store:
        def open_subject(self, subject):
            assert subject == 1
            signals = np.ones((4, 17, 6))
            signals[:2, 4] = 1000
            labels = np.array([1, 1, 2, 2])
            return signals, labels, np.ones((4, 17), bool)

    fit = fit_normalization(Store(), [1], {1: {4}}, seed=42)
    assert fit["low"][4] == [1] * 6
    assert np.allclose(fit["high"][4], 1, atol=2e-5)
    legacy = fit_normalization(Store(), [1], {1: {4}}, seed=42, exclude_held=False)
    assert legacy["high"][4] == [1000] * 6


@pytest.fixture
def small_bundle(tmp_path):
    cache, bundle = tmp_path / "cache", tmp_path / "bundle"
    cache.mkdir()
    bundle.mkdir()
    save_json(
        cache / "cache_manifest.json",
        {"subjects": {f"P{i:02d}": {"n_rows": 480} for i in (1, 2, 3)}},
    )
    rng = np.random.default_rng(17)
    for sid in (1, 2, 3):
        base = cache / f"P{sid:02d}"
        rng.normal(0, 0.2, size=(480, 17, 6)).astype(np.float32).tofile(
            base.with_suffix(".signals.dat")
        )
        np.ones(480, dtype=np.uint8).tofile(base.with_suffix(".labels.dat"))
        np.ones((480, 17), dtype=np.uint8).tofile(base.with_suffix(".valid.dat"))
    save_json(
        bundle / "holdout_map.json", {"window_samples": 120, "activity_to_locations": {"1": [6]}}
    )
    save_json(
        bundle / "split_manifest.json",
        {"fold": 0, "train_subjects": [1], "val_subjects": [2], "test_subjects": [3]},
    )
    save_json(
        bundle / "normalization.json",
        {
            "low": [[-1] * 6] * 17,
            "high": [[1] * 6] * 17,
            "fit_subjects": [1],
            "exclude_held_cells": True,
            "holdout_sha256": digest(bundle / "holdout_map.json"),
        },
    )
    for sid, name in [(1, "index_train.npz"), (2, "index_val_seen.npz")]:
        np.savez(bundle / name, subject=[sid] * 4, start=[0, 60, 120, 180], label=[1] * 4)
    np.savez(
        bundle / "test_holdout_manifest.npz",
        subject=[3] * 3,
        start=[0, 60, 120],
        label=[1] * 3,
        src_loc=[2, 4, 5],
        tgt_loc=[6] * 3,
    )
    return cache, bundle


def test_split_roles_and_fold_rejection(small_bundle):
    cache, bundle = small_bundle
    validate_bundle(bundle, 0, blind=True)
    train_ds, val_ds, test_ds = datasets(bundle, cache, 0)
    for ds in (train_ds, val_ds):
        for epoch in (0, 1, 10):
            ds.set_epoch(epoch)
            for i in range(len(ds)):
                row = ds[i]
                assert row["src_loc"] != 6 and row["tgt_loc"] != 6
                assert row["src_loc"] != row["tgt_loc"]
    assert test_ds[0]["tgt_loc"] == 6
    with pytest.raises(ValueError, match="Fold mismatch"):
        validate_bundle(bundle, 1)
    file = bundle / "split_manifest.json"
    split = json.loads(file.read_text())
    split["val_subjects"] = [1, 2]
    save_json(file, split)
    with pytest.raises(ValueError, match="overlap"):
        validate_bundle(bundle, 0)


def test_resume_and_incompatible_settings(small_bundle, tmp_path):
    cache, bundle = small_bundle
    config_file = tmp_path / "config.json"
    config = json.loads(Path("configs/blind_direct.json").read_text())
    config.update(
        {
            "base": 8,
            "cond_dim": 32,
            "steps": 3,
            "val_every": 1,
            "checkpoint_every": 1,
            "micro_batch": 1,
            "accumulate": 2,
        }
    )
    save_json(config_file, config)
    args = Namespace(
        cache=cache,
        bundle=bundle,
        fold=0,
        config=config_file,
        stage="direct",
        out=tmp_path / "full",
        guide=None,
        device="cpu",
        stop_after=None,
    )
    full = train(args)
    args.out = tmp_path / "paused"
    args.stop_after = 1
    assert train(args).name == "last.pt"
    args.stop_after = None
    resumed = train(args)
    assert train(args) == resumed
    a, b = (torch.load(path, weights_only=True) for path in (full, resumed))
    assert a["update"] == b["update"] == 3
    assert a["selected_update"] == b["selected_update"]
    assert all(torch.equal(value, b["model"][name]) for name, value in a["model"].items())
    config["dropout"] = 0.15
    save_json(config_file, config)
    with pytest.raises(ValueError, match="Resume identity mismatch"):
        train(args)
