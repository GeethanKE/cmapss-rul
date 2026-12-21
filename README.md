# Turbofan remaining useful life

A reproducible comparison of engine-level forecasting models on the four NASA C-MAPSS simulation subsets. The benchmark predicts cycles remaining at the last observed cycle of each test engine. It is a research exercise and has no operational safety validation.

[Data archive and attribution](https://zenodo.org/records/15346912) · [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

A. Saxena, K. Goebel, D. Simon and N. Eklund, *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM 2008.

## Results on 707 held-out engines

The GRU had the lowest test RMSE on FD003 and FD004. On FD001, removing the rolling means improved XGBoost by 1.36 cycles. On FD002 those features helped by 0.36 cycles. The small gaps are descriptive and may change with the seed. Ridge is the lightweight serving baseline.

[All results, validation IDs and export errors](metrics.json) · [Training](train.py) · [Scoring](metrics.py) · [API and load tests](SERVING.md)

| Subset | Fit / validation / test | Near failure | Conditions | Fault modes |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 80 / 20 / 100 | 25 | 1 | 1 |
| FD002 | 208 / 52 / 259 | 61 | 6 | 1 |
| FD003 | 80 / 20 / 100 | 20 | 1 | 2 |
| FD004 | 200 / 49 / 248 | 53 | 6 | 2 |

The archive's FD004 text summary swaps the train and test counts. We counted 249 training units and 248 test units, with 248 matching labels. All errors below are in cycles except the dimensionless sum. Lower is better.

| Subset | Model | Validation RMSE | Test RMSE | NASA sum | Near RMSE | Near MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | Ridge | 25.39 | 21.27 | 1,148.8 | 24.57 | 20.14 |
| FD001 | XGBoost | 27.18 | 19.24 | 1,036.3 | 19.08 | 11.32 |
| FD001 | XGBoost without means | 25.61 | 17.89 | 583.9 | 15.53 | 9.59 |
| FD001 | GRU | 21.43 | 19.64 | 1,233.9 | 5.86 | 4.11 |
| FD002 | Ridge | 24.76 | 31.81 | 14,781.2 | 20.55 | 17.44 |
| FD002 | XGBoost | 22.06 | 27.66 | 9,078.0 | 9.83 | 6.30 |
| FD002 | XGBoost without means | 22.09 | 28.02 | 9,127.9 | 10.06 | 6.42 |
| FD002 | GRU | 18.98 | 28.65 | 13,840.6 | 8.36 | 5.68 |
| FD003 | Ridge | 25.73 | 22.47 | 2,104.4 | 21.75 | 16.69 |
| FD003 | XGBoost | 24.74 | 20.48 | 1,460.6 | 14.21 | 8.83 |
| FD003 | XGBoost without means | 25.23 | 19.77 | 2,008.5 | 8.59 | 4.93 |
| FD003 | GRU | 22.63 | 17.50 | 1,251.7 | 6.17 | 4.34 |
| FD004 | Ridge | 25.44 | 34.83 | 12,479.1 | 28.30 | 23.98 |
| FD004 | XGBoost | 18.21 | 29.76 | 6,659.2 | 12.63 | 8.61 |
| FD004 | XGBoost without means | 21.34 | 30.16 | 7,175.5 | 12.55 | 9.45 |
| FD004 | GRU | 19.21 | 28.37 | 6,504.4 | 12.02 | 9.47 |

## Protocol

1. Use the official train and test files separately. Shuffle training engine IDs with seed 2027 within each subset. Reserve floor(20%) of engines for validation and cut each trajectory 1 to 150 cycles before failure, bounded by its length, with seed 2028. Use the same fixed models on validation and test. No test row participates in fitting.
2. Within each operating regime (rounded first setting), fit means and standard deviations for 14 sensors on training engines alone. Clip standardized inputs at ±8. Use 20 consecutive cycles, padded on the left with the first observed row for short histories. Cap training targets and predictions at 125 cycles. Score the original uncapped labels.
3. Ridge and XGBoost use the last row, trailing sensor means and age. The ablation drops only the means. A 24-unit GRU reads the ordered sequence and combines its final state with age. Train for eight CPU epochs with Adam. Settings and other hyperparameters are fixed in [train.py](train.py).
4. Score once at each engine's final observed cycle. For error e = predicted − actual, sum exp(−e/13) − 1 when early and exp(e/10) − 1 otherwise. An equally large late estimate costs more. Compare NASA sums within subsets since sample counts vary. Near failure means actual remaining life ≤30 cycles.

Short validation slices can be noisy. No uncertainty across seeds or transfer to real engines was measured. Capping can understate long remaining lives. The asymmetric score is sensitive to a handful of large errors.

## Reproduce

Use a Python 3.11 virtual environment. On macOS, XGBoost requires the OpenMP runtime. Linux users can install the matching PyTorch CPU wheel first.

```sh
python -m pip install -r training.txt httpx==0.28.1
curl -fL https://zenodo.org/records/15346912/files/CMAPSSData.zip -o CMAPSSData.zip
python train.py CMAPSSData.zip
python -m unittest -v
```

Training checks the archive SHA-256, then writes [model coefficients](models.json) and [metrics](metrics.json). Exact floating-point results may vary with the CPU and numerical libraries. Run the service tests in [SERVING.md](SERVING.md) to verify deployment.
