# Report-derived aggregates

Rebuild these tables from the original paired report ZIP or from its extracted folder.

```sh
python results/rebuild.py --paired data/R1_paired_REPORT.zip --out results
```

| Output | Input members in the paired report | Aggregation |
| --- | --- | --- |
| [reconstruction.csv](reconstruction.csv) | `rows_F0.csv.gz` through `rows_F4.csv.gz`, checked against `reproduction.csv` | Pool window nRMSE by original protocol |
| [paired_waveforms.csv](paired_waveforms.csv) | `historical/paired_windows.csv.gz`, checked against `historical/paired_metrics.csv` | Mean within participant, then paired bootstrap over participants |
| [paired_comparators.csv](paired_comparators.csv) | `historical/paired_windows.csv.gz` | Paired participant differences from Ref16, including archived baselines and noise diagnostics |
| [shuffle_control.csv](shuffle_control.csv) | `historical/paired_windows.csv.gz` | Shuffled minus intact nRMSE, paired within participant |
| [latency.csv](latency.csv) | `cost.csv`, `hardware.json` | Batch-one measurements from the report, with CPU/GPU identified |

The bootstrap uses 10,000 resamples of participant means and reports percentile bounds. Positive comparator-minus-reference differences favor the reference for error metrics. Correlation uses the same subtraction but larger correlations are preferable. The separate Direct audit provides evidence for the historical guide-selection limitation.

The release omits the short blind, corrected external and full-budget blind numerical tables because the corresponding report packages and supporting rows were unavailable. The old consolidated results spreadsheet and figure notebook were excluded from the table build.
