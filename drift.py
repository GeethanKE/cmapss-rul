"""Measure a standardized sensor mean shift in samples, independently of HTTP."""

import json

import numpy as np

SIZE = 32
THRESHOLD = 0.75


def first_alarm(series):
    if len(series) < SIZE:
        return None
    means = np.convolve(series, np.ones(SIZE) / SIZE, "valid")
    alarms = np.flatnonzero(np.abs(means) >= THRESHOLD)
    return int(alarms[0]) + SIZE if len(alarms) else None


def simulate():
    rng = np.random.default_rng(2027)
    delays, early, missed, controls = [], 0, 0, 0
    for _ in range(500):
        x = rng.normal(size=320)
        controls += first_alarm(x) is not None
        x[256:] += 2
        alarm = first_alarm(x)
        if alarm is None:
            missed += 1
        elif alarm <= 256:
            early += 1
        else:
            delays.append(alarm - 256)
    return {
        "trials": 500,
        "control_alarms": controls,
        "early": early,
        "missed": missed,
        "detections": len(delays),
        "median": float(np.median(delays)),
        "p95": float(np.percentile(delays, 95)),
    }


if __name__ == "__main__":
    print(json.dumps(simulate(), indent=2))
