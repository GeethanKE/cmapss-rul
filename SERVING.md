# Ridge prediction service

The image serves four small CPU models and their fitted transformations from [models.json](models.json). Input to `POST /predict` includes a subset (FD001 through FD004), the positive integer cycle number and a history array. Supply exactly the last min(cycle, 20) contiguous rows, oldest first. Each row holds the three settings and 21 sensors in NASA order. Exclude unit ID, cycle and target. The response is a bounded estimate of remaining cycles.

## Offline parity

```sh
docker build -t rul .
docker run --rm -p 127.0.0.1:8000:8000 rul
# In another shell with requirements.txt installed
python verify.py
python verify.py --archive CMAPSSData.zip
```

Alternatively, start a single local worker with `python -m uvicorn api:app --host 127.0.0.1 --port 8000 --no-access-log`. CI checks the container on 16 synthetic histories across four subsets, including padding boundaries. Verification uses absolute tolerance 1e-8 cycles, zero relative tolerance.

Across all 707 official test endpoints, the maximum offline error from exporting scikit-learn coefficients was 2.85 × 10⁻¹⁴ cycles or less. The local HTTP response matched exported offline inference exactly for each endpoint. The service deliberately deploys the interpretable ridge baseline, which had higher test RMSE than the GRU on all subsets.

## Local k6 experiment

On Apple M4, 16 GiB RAM, Python 3.11.18 and k6 v2.4.0, one local Uvicorn worker handled a 15-second closed loop at each concurrency. Each user cycled through four synthetic 20-row inputs. The client and server shared a machine. All responses were checked for HTTP 200 and a finite estimate in [0, 125].

| Virtual users | Requests | Requests/s | HTTP p95 (ms) | HTTP errors | Failed checks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 39,797 | 2,653 | 0.401 | 0% | 0 |
| 8 | 56,891 | 3,792 | 2.697 | 0% | 0 |
| 32 | 58,023 | 3,867 | 10.023 | 0% | 0 |

```sh
for v in 1 8 32; do
  k6 run --no-usage-report -e VUS=$v --summary-export k6-$v.json load.js
done
python drift.py
```

From eight to 32 clients, p95 rose almost fourfold for about 2% extra throughput. These single-run results exclude external network latency and cannot establish a production capacity limit.

## Separate controlled shift

[drift.py](drift.py) tests a rolling mean detector on 500 independent simulated streams. Each starts with 256 standard normal observations and ends with 64 observations shifted by +2 standard deviations. Alarm when the absolute 32-sample mean reaches 0.75. Delay starts at one for an alert on the first shifted observation.

The median delay was **13 samples**, p95 **17 samples**. There were 500 detections, zero early alarms, zero misses and zero alarms on matched unshifted controls. This measures a known abrupt change in a standardized input. It does not measure production drift or HTTP latency.
