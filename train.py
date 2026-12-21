"""Run the four pre-specified C-MAPSS experiments on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from xgboost import XGBRegressor

from inference import CAP, COLUMNS, WINDOW, features, fit_normalizer, normalize, predict
from metrics import score_rul

SHA = "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f"
SEED = 2027


def load_engines(archive, name):
    data = np.loadtxt(archive.open(name))
    if data.shape[1] != 26 or not np.isfinite(data).all():
        raise ValueError("unexpected NASA file")
    blocks = np.split(data, np.flatnonzero(np.diff(data[:, 0])) + 1)
    for i, block in enumerate(blocks, 1):
        if not np.all(block[:, 0] == i) or not np.array_equal(
            block[:, 1], np.arange(1, len(block) + 1)
        ):
            raise ValueError("unexpected unit IDs or cycles")
    return [b[:, 2:] for b in blocks]


def split(n):
    ids = np.random.default_rng(SEED).permutation(n)
    val, fit = np.split(ids, [n // 5])
    return np.sort(fit), np.sort(val)


def samples(engines, stats, endpoints=False):
    # Process each trajectory separately so no feature window crosses engines.
    windows, ages, labels = [], [], []
    for engine in engines:
        x = normalize(engine, stats)
        padded = np.pad(x, ((WINDOW - 1, 0), (0, 0)), mode="edge")
        idx = np.array([len(x) - 1]) if endpoints else np.arange(len(x))
        windows.append(padded[idx[:, None] + np.arange(WINDOW)])
        ages.extend(idx + 1)
        labels.extend(len(x) - idx - 1)
    return np.concatenate(windows), np.array(ages), np.minimum(labels, CAP)


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(len(COLUMNS), 24, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(25, 1), nn.Sigmoid())

    def forward(self, x, age):
        _, state = self.gru(x)
        return self.readout(torch.cat([state[0], age[:, None] / 100], dim=1)).flatten()


def gru_predictions(x, age, y, windows, cycles):
    torch.manual_seed(SEED)
    model = Sequence()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    data, times, labels = [
        torch.as_tensor(v, dtype=torch.float32) for v in (x, age, y / CAP)
    ]
    for _ in range(8):
        for idx in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(data[idx], times[idx]), labels[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        return CAP * model(torch.Tensor(windows), torch.Tensor(cycles)).numpy()


def experiment(archive, subset):
    engines = load_engines(archive, f"train_{subset}.txt")
    test = load_engines(archive, f"test_{subset}.txt")
    labels = np.loadtxt(archive.open(f"RUL_{subset}.txt"))
    fit_ids, val_ids = split(len(engines))
    fit = [engines[i] for i in fit_ids]
    valid = [engines[i] for i in val_ids]
    rng = np.random.default_rng(SEED + 1)
    remaining = np.array([rng.integers(1, min(151, len(e))) for e in valid])
    truncated = [e[:-d] for d, e in zip(remaining, valid, strict=True)]
    stats = fit_normalizer(np.concatenate(fit))
    x, age, y = samples(fit, stats)
    windows, cycles, _ = samples(truncated + test, stats, endpoints=True)
    train, evaluation = features(x, age), features(windows, cycles)
    ridge = Ridge(alpha=10).fit(train, y)
    predictions = {"ridge": ridge.predict(evaluation)}
    # Identical tree settings isolate the value of historical sensor means.
    for name, keep in [
        ("xgb", slice(None)),
        ("xgb_current", [*range(len(COLUMNS)), -1]),
    ]:
        tree = XGBRegressor(
            n_estimators=130,
            max_depth=4,
            learning_rate=0.08,
            tree_method="hist",
            random_state=SEED,
            n_jobs=2,
        )
        tree.fit(train[:, keep], y)
        predictions[name] = tree.predict(evaluation[:, keep])
    predictions["gru"] = gru_predictions(x, age, y, windows, cycles)
    result = {
        "fit": len(fit),
        "val_ids": (val_ids + 1).tolist(),
        "validation": {},
        "test": {},
    }
    for name, pred in predictions.items():
        p = np.clip(pred, 0, CAP)
        result["validation"][name] = score_rul(remaining, p[: len(valid)])
        result["test"][name] = score_rul(labels, p[len(valid) :])
    model = {
        "coef": ridge.coef_.tolist(),
        "intercept": float(ridge.intercept_),
        "stats": stats,
    }
    deployed = [predict(model, e[-WINDOW:], len(e)) for e in test]
    expected = np.clip(predictions["ridge"][len(valid) :], 0, CAP)
    np.testing.assert_allclose(deployed, expected, rtol=0, atol=1e-8)
    result["max_export_error"] = float(np.max(np.abs(deployed - expected)))
    return model, result


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("archive", type=Path)
    args = arg.parse_args()
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != SHA:
        raise ValueError("C-MAPSS checksum mismatch")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    models, results = {}, {}
    with ZipFile(args.archive) as data:
        for subset in ["FD001", "FD002", "FD003", "FD004"]:
            models[subset], results[subset] = experiment(data, subset)
            print(
                subset,
                {k: round(v["rmse"], 2) for k, v in results[subset]["test"].items()},
                flush=True,
            )
    for filename, obj in [("models.json", models), ("metrics.json", results)]:
        Path(filename).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
