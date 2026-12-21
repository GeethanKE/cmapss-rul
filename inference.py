"""Causal feature extraction and portable ridge inference."""

import numpy as np

WINDOW = 20
# NASA sensor numbers start at one, after the three settings.
COLUMNS = [i + 2 for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
CAP = 125.0


def fit_normalizer(rows):
    stats = {}
    group = np.rint(rows[:, 0]).astype(int)
    for key in np.unique(group):
        sensors = rows[group == key][:, COLUMNS]
        mean, sd = sensors.mean(axis=0), sensors.std(axis=0)
        stats[str(key)] = [mean.tolist(), np.where(sd > 1e-6, sd, 1.0).tolist()]
    return stats


def normalize(rows, stats):
    group = np.rint(rows[:, 0]).astype(int)
    out = np.empty((len(rows), len(COLUMNS)))
    for key in np.unique(group):
        if str(key) not in stats:
            raise ValueError("unknown operating condition")
        mean, sd = stats[str(key)]
        mask = group == key
        out[mask] = (rows[mask][:, COLUMNS] - mean) / sd
    return np.clip(out, -8, 8)


def features(windows, cycles):
    return np.column_stack((windows[:, -1], windows.mean(axis=1), cycles / 100))


def predict(model, history, cycle):
    """Use the latest 20 consecutive rows with first-observation padding."""
    rows = np.asarray(history, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 24
        or len(rows) != min(cycle, WINDOW)
        or cycle < 1
    ):
        raise ValueError("supply the last min(cycle, 20) observations of width 24")
    if not np.isfinite(rows).all() or np.any(np.abs(rows) > 1e8):
        raise ValueError("invalid telemetry")
    x = normalize(rows, model["stats"])
    window = np.pad(x, ((WINDOW - len(x), 0), (0, 0)), mode="edge")
    features_at_end = features(window[None], np.array([cycle]))[0]
    return float(np.clip(features_at_end @ model["coef"] + model["intercept"], 0, CAP))
