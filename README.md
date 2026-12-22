# DiffusionRef-IMU

**DiffusionRef-IMU: Guide-Anchored Residual Diffusion for Cross-Location Inertial Waveform Reconstruction**

DiffusionRef-IMU estimates a six-channel target waveform from a synchronized source IMU at another body location. Inference uses a two-second source window, its activity label, and the source and target location IDs. The main comparison uses recorded activity labels. A separate diagnostic supplies labels predicted by a source-only classifier.

![DiffusionRef-IMU architecture showing the Direct guide and residual diffusion refiner](images/diffref.png)

## Installation

Create a Python 3.11+ environment and install PyTorch for your CPU or GPU using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Then run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python -m examples.cpu
```

The synthetic example checks shape, finite values, frozen-guide gradients and repeatable zero-start DDIM. Its untrained predictions demonstrate code execution only.

## Data and reproduction

The main dataset has 30 participants, 17 anatomical locations and 12 activities. A two-second window at 60 Hz contains 120 samples of accelerometer X/Y/Z and gyroscope X/Y/Z. The dataset providers publish the data and their terms separately.

- Feng et al., main multi-location IMU dataset. [Figshare record](https://doi.org/10.6084/m9.figshare.30234940)
- Grouvel et al., daily living tasks. [Zenodo record](https://doi.org/10.5281/zenodo.15081742)
- Rivas-Caicedo et al., wearable IMU data. [Zenodo record](https://doi.org/10.5281/zenodo.15830858)

The [reproduction guide](docs/reproduction.md) gives the data and checkpoint layouts, cache preparation, one-fold training and resume commands, held-fold evaluation, historical checkpoint requirements and external array schema. Use a separate process and output directory for each GPU and fold.

The Direct model is a conditioned 1D U-Net. The refiner freezes Direct and learns the target-minus-guide residual with a 1,000-step cosine schedule and velocity prediction. Its 18 input channels carry the noisy residual, source and guide. The primary prediction uses deterministic zero-start DDIM with 16 steps and adds the guide once.

## Verified results

| Original protocol | Participants | Windows | Direct nRMSE | DiffusionRef-16 nRMSE | Relative reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five folds | 30 | 10,240 | 0.090262 | 0.087538 | 3.02% |
| Folds 0 and 1 | 12 | 4,096 | 0.086789 | 0.084178 | 3.01% |

Each window's nRMSE is its RMSE divided by two on the normalized scale. The table pools windows and computes the relative reduction from the unrounded means. With equal participant weighting, the paired Direct minus DiffusionRef-16 difference across five folds was 0.002746 nRMSE (95% participant bootstrap interval 0.002383 to 0.003119). DiffusionRef-16 had lower mean nRMSE for 30 of 30 participants and lower nRMSE on 8,126 of 10,240 windows.

The [results guide](results/README.md) links each public table to the script and report inputs. These values were recomputed from completed reports. The source rows and checkpoints stay private.

## Limits

Historical Direct guide selection used validation windows from the held activity–location combinations. The original five-fold result therefore tests transfer to held participants under that selection protocol. It does not establish blind selection.

The full-budget blind protocol covers two folds and one map. The shorter blind runs used different optimization settings, so the comparison cannot isolate training duration. The blind and corrected external report packages were unavailable for release verification. Their numerical results are omitted. External site aliases and unit sensitivity are diagnostics. They do not establish coordinate alignment or cross-device equivalence.

## Citation and license

Cite the software using [CITATION.cff](CITATION.cff). Authors are M. M. Golam Hafiz, Safia Akter Simi, Md. Rakibul Islam and M. F. Mridha. The project code uses the [MIT license](LICENSE). Dataset terms remain with the respective providers.
