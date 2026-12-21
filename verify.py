"""Compare offline and live outputs for synthetic fixtures or every NASA endpoint."""

import argparse
import json
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from inference import COLUMNS, WINDOW, predict

MODELS = json.loads(Path(__file__).with_name("models.json").read_text())
TOLERANCE = 1e-8


def synthetic(subset, cycle):
    stats = MODELS[subset]["stats"]
    rows = []
    for i in range(min(cycle, WINDOW)):
        key = sorted(stats)[i % len(stats)]
        mean, scale = np.asarray(stats[key])
        row = np.zeros(24)
        row[0] = int(key)
        row[COLUMNS] = mean + scale * np.sin(i / 4)
        rows.append(row.tolist())
    return {"subset": subset, "cycle": cycle, "history": rows}


def cases(archive=None):
    if archive is None:
        for subset in MODELS:
            for cycle in (1, 19, 20, 130):
                yield synthetic(subset, cycle)
        return
    with ZipFile(archive) as z:
        for subset in MODELS:
            a = np.loadtxt(z.open(f"test_{subset}.txt"))
            for x in np.split(a, np.flatnonzero(np.diff(a[:, 0])) + 1):
                yield {
                    "subset": subset,
                    "cycle": len(x),
                    "history": x[-WINDOW:, 2:].tolist(),
                }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    errors = []
    for case in cases(args.archive):
        expected = predict(MODELS[case["subset"]], case["history"], case["cycle"])
        req = urllib.request.Request(
            "http://127.0.0.1:8000/predict",
            json.dumps(case).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as response:
            actual = json.load(response)["remaining_cycles"]
        errors.append(abs(actual - expected))
    if len(errors) != (707 if args.archive else 16) or not np.all(
        np.array(errors) <= TOLERANCE
    ):
        raise RuntimeError("prediction parity failed")
    print(f"{len(errors)} endpoints, max absolute error {max(errors):.4g} cycles")


if __name__ == "__main__":
    main()
