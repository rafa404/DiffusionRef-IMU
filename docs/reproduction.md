# Reproduce a fold

Run the commands from the repository root after installing the [requirements](../requirements.txt). Example inputs and outputs live in gitignored `data/` and `runs/`. The release includes neither participant data nor pretrained weights.

## Prepare inputs

Obtain the main dataset through the [provider](https://doi.org/10.6084/m9.figshare.30234940). Point `--raw` at the extracted directory containing `P01.csv` through `P30.csv`. The cache reader uses the `Activity` column and the six accelerometer and gyroscope axis columns for each site. The ordered [body sites, channel names and activity IDs](../diffusionref/data.py) match the original workers. Activity IDs are 1–12 and location IDs are 0–16. The raw labels are required for building indices.

```sh
python -m diffusionref cache --raw data/main --cache data/cache
python -m diffusionref prepare --cache data/cache --fold 0 --protocol blind --bundle data/blind-f0
```

Fold preparation uses five shuffled participant splits, 120-sample windows and a 60-sample stride within constant-label segments. Train, validation and test participants are disjoint. The default map uses the recovered seed 2026. Pass `--map path/to/holdout_map.json` to use another map with the same schema. Each train or seen-validation window draws source and target from observed sites. Blind preparation also excludes held activity–location values when fitting the train-only, per-site/channel 0.5th and 99.5th percentiles. Normalized training values and targets are bounded to [-1, 1]. In the historical paired evaluator, DiffusionRef output is bounded to [-1.2, 1.2].

A fresh bundle contains `split_manifest.json`, `holdout_map.json`, `normalization.json`, `index_train.npz`, `index_val_seen.npz` and `test_holdout_manifest.npz`. The original policy also builds `val_holdout_manifest.npz`. For exact historical inference, use the original indices and fold normalization from the corresponding experiment. Row order matters for fixed-noise diagnostics.

## Train or load Direct

The following trains a guide for a newly prepared blind fold. [The example guide settings](../configs/blind_direct.json) are portable. The original blind guide-selection worker and its selected checkpoints are separate inputs for exact blind reproduction.

```sh
python -m diffusionref train --stage direct --config configs/blind_direct.json --cache data/cache --bundle data/blind-f0 --fold 0 --out runs/blind-f0/direct --device cuda:0
```

For the historical selection policy use `prepare --protocol original` and [the original-policy Direct configuration](../configs/original_direct.json). The launcher exposes held-validation selection. The original worker evaluated that criterion per epoch and included an early-stop gate. Use the actual historical Direct guide for the published comparison. This launcher has periodic validation and a fixed update budget.

## Fit the refiner and evaluate

```sh
python -m diffusionref train --stage refiner --config configs/blind_fixed_budget.json --cache data/cache --bundle data/blind-f0 --fold 0 --guide runs/blind-f0/direct/final.pt --out runs/blind-f0/refiner --device cuda:0
python -m diffusionref evaluate --config configs/blind_fixed_budget.json --cache data/cache --bundle data/blind-f0 --fold 0 --guide runs/blind-f0/direct/final.pt --refiner runs/blind-f0/refiner/final.pt --out runs/blind-f0/evaluation --device cuda:0
```

Repeat the training command to resume from `last.pt`. Add `--stop-after N` to save at an update boundary during a test run. The checkpoint contains optimizer, scheduler, EMA, GradScaler, RNG and batch cursor state. Each run directory is locked during training and checkpoint files are replaced atomically. A matching completed job is skipped. Use one directory per method and fold. One GPU process runs one fold. With two GPUs, start separate commands with distinct fold bundles, run directories and device IDs.

The [original five-fold refiner configuration](../configs/original_refiner.json) preserves the recovered network size, optimizer, microbatch size, accumulation, schedule and loss coefficients. Historical archives named the residual U-Net after CompFlow. CompFlow integrates a flow field with Heun steps. DiffusionRef uses the same denoiser architecture with a diffusion velocity objective and DDIM. Deterministic residual refinement uses its own direct residual network. The recovered baseline objectives and samplers are in [baselines.py](../diffusionref/baselines.py). The training entry point accepts `--stage deterministic` and `--stage compflow`. The paired report labels comparator results sourced from archived runs.

For original inference, use each fold's `direct_guide.pt` and `diffusionref_final_ema.pt`, the original config, and the matching bundle. Pass their separately verified SHA-256 values as `--guide-sha256` and `--refiner-sha256`. Released endpoints embed their fold and bundle identity. Training resumes from this release's checkpoints. Historical training state uses a different schema. Load weight files from trusted sources.

The recovered original config used AdamW at 0.0001 learning rate and weight decay, cosine decay to 5%, clipping at 1, FP16, EMA decay 0.9998 and two microbatches of 128 per worker. The final EMA is primary. The recovered worker increments its counter after each scaler call, including a skipped AMP update if one occurred. This launcher counts successful optimizer updates. The paired artifact checks the historical counter and final checkpoint. It does not record skipped steps.

Original notebooks use Kaggle with two Tesla T4 GPUs for independent workers. The [blind fixed-budget template](../configs/blind_fixed_budget.json) uses the same listed optimizer and loss settings, and validation monitors the run. For the reported blind design, folds 0 and 1 were assigned one per T4 and reused their selected frozen guides. The later external design assigned one dataset per GPU. The later run logs were unavailable for independent verification. No effective batch-size multiplier applies across workers.

The refiner loss is velocity MSE plus 1.5 times endpoint MSE, 0.05 times endpoint L1 and 0.02 times first-difference MSE. For a fixed time and unclamped reconstruction, endpoint MSE equals velocity MSE times one minus cumulative alpha. The [endpoint-MSE ablation template](../configs/blind_no_endpoint_mse.json) switches that term off while retaining endpoint L1 and first-difference MSE. Track validation-selected and fixed-budget endpoints separately with `select: seen` and `select: final`. The released templates cannot recover the missing short-run study design or rotated map.

Evaluation writes private paired rows and public-style aggregate means. Optional `--noise-draws 8` adds fixed, seeded and multi-sample diagnostics. Optional `--shuffle-control` uses different non-overlapping windows within the same activity and source site. Optional `--activity-checkpoint` takes an original source-only classifier state dict and compares labels inferred from the source input with recorded labels. Dispersion across noise draws measures sensitivity to initialization. It does not estimate calibrated uncertainty.

## External diagnostic inputs

The [external array adapter](../diffusionref/external.py) expects a synchronized two-second float array with shape `[2 * native_rate, number_of_sites, 6]`, and the ordered external site names. Supply the paired sites and a separately matched activity ID. Its [settings file](../configs/external_diagnostic.json) records the source rates and shared activity IDs. Raw archives require segmentation and alignment before this adapter. Save each processed window as an NPZ with arrays `x` and `sites`. Provide a private CSV with columns `file,subject,src,tgt,activity`, where `file` is relative to the manifest and the site and activity strings match the dataset settings.

```sh
python -m diffusionref external --config configs/blind_fixed_budget.json --cache data/cache --bundle data/blind-f0 --fold 0 --guide runs/blind-f0/direct/final.pt --refiner runs/blind-f0/refiner/final.pt --dataset grouvel --scale stored --manifest data/grouvel/windows.csv --out runs/external/fold0-grouvel --device cuda:0
```

Run the second scale condition into another output directory. The command evaluates the manifest you supply. The available earlier preprocessing notebook is distinct from the corrected evaluation worker.

The adapter maps Grouvel LF/RF to left/right feet and LA/RA to the corresponding forearms. Saldaña chest, left knee and right hand use the original approximate aliases. The adapter compares stored scale with the explicit assumption of g and degrees per second, using factors 9.80665 and π/180 for acceleration and gyroscope channels. Select the scale from the data provenance or label it as a sensitivity condition. Keep bounded target nRMSE separate from errors computed against the unbounded normalized target. The corrected external experiment needs its separate processed inputs, sampling manifests and report.

## Checks and result tables

```sh
python -m pip install pytest
python -m pytest -q
python results/rebuild.py --paired data/R1_paired_REPORT.zip
```

See the [table provenance](../results/README.md) for the expected private inputs.
