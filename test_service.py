import json
import math
import unittest

import numpy as np
from fastapi.testclient import TestClient

from api import app
from drift import first_alarm
from inference import predict
from metrics import score_rul
from verify import MODELS, TOLERANCE, cases, synthetic


class TestScores(unittest.TestCase):
    def test_units_and_penalty_direction(self):
        r = score_rul([30, 50], [17, 60])
        self.assertEqual(r["near_n"], 1)
        self.assertEqual(r["near_mae"], 13)
        self.assertAlmostEqual(r["nasa_score"], 2 * math.expm1(1))
        self.assertAlmostEqual(r["rmse"], math.sqrt(269 / 2))
        self.assertGreater(
            score_rul([30], [40])["nasa_score"], score_rul([30], [20])["nasa_score"]
        )

    def test_empty_slice_is_json_null(self):
        r = score_rul([31], [31])
        self.assertIsNone(r["near_rmse"])
        self.assertIsNone(r["near_mae"])
        json.dumps(r, allow_nan=False)

    def test_no_broadcast_or_invalid_numbers(self):
        for x, y in [
            ([], []),
            ([1], [2, 3]),
            ([[1]], [2]),
            ([np.nan], [1]),
            ([False], [1]),
        ]:
            with self.assertRaises(ValueError):
                score_rul(x, y)
        with self.assertRaises(OverflowError):
            score_rul([0], [10000])

    def test_delay_counts_first_changed_sample_as_one(self):
        self.assertEqual(first_alarm([0] * 64 + [2] * 32), 64 + 12)
        self.assertIsNone(first_alarm([0] * 100))


class TestService(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_exported_linear_weights(self):
        for model in MODELS.values():
            mean, _ = model["stats"]["0"]
            row = np.zeros(24)
            row[[4, 5, 6, 9, 10, 11, 13, 14, 15, 16, 17, 19, 22, 23]] = mean
            expected = model["intercept"] + model["coef"][-1]
            self.assertAlmostEqual(
                predict(model, [row] * 20, 100), np.clip(expected, 0, 125)
            )

    def test_synthetic_http_parity(self):
        for case in cases():
            response = self.client.post("/predict", json=case)
            self.assertEqual(response.status_code, 200)
            expected = predict(MODELS[case["subset"]], case["history"], case["cycle"])
            self.assertAlmostEqual(
                response.json()["remaining_cycles"], expected, delta=TOLERANCE
            )

    def test_invalid_observations(self):
        case = synthetic("FD001", 1)
        for mutation in (
            {"subset": "FD005"},
            {"cycle": 2},
            {"history": []},
            {"history": [[1] * 23]},
            {"history": [[10] * 24]},
            {"history": [[1e9] * 24]},
            {"cycle": False},
            {"target": 100},
        ):
            self.assertEqual(
                self.client.post("/predict", json=case | mutation).status_code, 422
            )
