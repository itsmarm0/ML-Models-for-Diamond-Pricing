"""Tests for data quality and the leakage-safe evaluation split."""
import unittest

import numpy as np
import pandas as pd

from analysis import FEATURES, TIERS, load_data, make_preprocessor, price_tiers, split_data


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.x_train, cls.x_test, cls.y_train, cls.y_test, cls.boundaries = split_data(cls.data)

    def test_data_cleaning(self):
        self.assertFalse(self.data.isna().any().any())
        self.assertFalse(self.data.duplicated().any())
        self.assertTrue((self.data[["x", "y", "z", "carat", "price"]] > 0).all().all())

    def test_no_target_features(self):
        self.assertEqual(list(self.x_train.columns), FEATURES)
        self.assertEqual(list(self.x_test.columns), FEATURES)
        self.assertNotIn("price", FEATURES)
        self.assertNotIn("price_category", FEATURES)

    def test_no_overlap(self):
        train_hashes = set(pd.util.hash_pandas_object(self.x_train, index=False))
        test_hashes = set(pd.util.hash_pandas_object(self.x_test, index=False))
        self.assertFalse(train_hashes.intersection(test_hashes))

    def test_training_only_price_boundaries(self):
        expected = self.data.loc[self.x_train.index, "price"].quantile([.25, .50, .75])
        np.testing.assert_allclose(self.boundaries, expected.to_numpy())
        labels = price_tiers(pd.Series([-1, *self.boundaries, self.boundaries[-1] + 1]), self.boundaries)
        self.assertEqual(labels.astype(str).tolist(), ["Low", "Low", "Mid", "High", "Very High"])
        self.assertEqual(set(self.y_test.unique()), set(TIERS))

    def test_unknown_category(self):
        preprocessor = make_preprocessor().fit(self.x_train)
        example = self.x_test.iloc[[0]].copy()
        example["cut"] = "Unseen"
        result = preprocessor.transform(example)
        self.assertTrue(np.isfinite(result).all())

    def test_reproducible_split(self):
        again = split_data(self.data)
        self.assertTrue(self.x_train.equals(again[0]))
        self.assertTrue(self.x_test.equals(again[1]))


if __name__ == "__main__":
    unittest.main()

