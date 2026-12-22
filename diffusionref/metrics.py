"""Waveform and paired statistics."""

import numpy as np


def nrmse(pred, target):
    return (pred - target).square().mean(dim=(-2, -1)).sqrt() / 2


def bootstrap_mean(values, *, seed=20456, draws=10000):
    """Percentile interval for an equal-participant mean of paired differences."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    index = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    return tuple(np.quantile(values[index].mean(axis=1), [0.025, 0.975]))


def rm(x):
    return np.sqrt(np.nanmean(np.square(x), axis=tuple(range(1, x.ndim))))


def norm3(x):
    return np.linalg.norm(x, axis=1)


def wave(z, t, p, y):
    # z,t in normalised coordinates. p,y before target clipping, in the stated units.
    ans = {"nrmse": rm(z - t) / 2}
    for tag, g in [("acc", slice(0, 3)), ("gyr", slice(3, 6))]:
        a, b = z[:, g], t[:, g]
        x, w = p[:, g], y[:, g]
        ac = a - a.mean(-1, keepdims=True)
        bc = b - b.mean(-1, keepdims=True)
        den = np.linalg.norm(ac, axis=-1) * np.linalg.norm(bc, axis=-1)
        rr = np.divide((ac * bc).sum(-1), den, out=np.full_like(den, np.nan), where=den > 1e-8)
        count = np.isfinite(rr).sum(1)
        corr = np.nansum(rr, axis=1) / np.maximum(count, 1)
        corr[count == 0] = np.nan

        def fft(v):
            return np.log1p(np.abs(np.fft.rfft(v, axis=-1, norm="ortho"))[..., 1:])

        for k, v in dict(
            nrmse=rm(a - b) / 2,
            corr=corr,
            valid_axes=count,
            diff_rmse=rm(np.diff(a - b, axis=-1)),
            spectrum_rmse=rm(fft(ac) - fft(bc)),
            axis_rmse=rm(x - w),
            magnitude_rmse=rm(norm3(x) - norm3(w)),
            rms_feature_ae=np.abs(rm(norm3(x)) - rm(norm3(w))),
        ).items():
            ans[tag + "_" + k] = v
    return ans
