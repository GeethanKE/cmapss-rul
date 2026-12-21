import unittest

import numpy as np

from inference import fit_normalizer
from train import samples, split


class TestTraining(unittest.TestCase):
    def test_engine_partition(self):
        for n in (100, 260, 248):
            a, b = split(n)
            self.assertFalse(set(a).intersection(b))
            self.assertEqual(sorted([*a, *b]), list(range(n)))

    def test_padding_does_not_cross_units_or_see_future_rows(self):
        a, b = np.zeros((22, 24)), np.zeros((2, 24))
        a[:, 4] = np.arange(len(a))
        b[:, 4] = 200
        stats = fit_normalizer(a)
        windows, ages, labels = samples([a, b], stats)
        self.assertEqual(ages[-2], 1)
        self.assertEqual(labels[-2], 1)
        np.testing.assert_allclose(windows[22, :, 0], 8.0)
        a[21, 4] = -200
        newer, _, _ = samples([a, b], stats)
        np.testing.assert_array_equal(windows[:21], newer[:21])
