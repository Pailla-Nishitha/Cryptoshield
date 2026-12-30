import unittest
from types import SimpleNamespace

import numpy as np

from research.src.train_baseline_models import positive_class_probabilities


class PositiveClassProbabilityTests(unittest.TestCase):
    def test_selects_class_one_when_classes_are_zero_then_one(self):
        estimator = SimpleNamespace(classes_=np.array([0, 1]))
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8]])

        selected = positive_class_probabilities(estimator, probabilities)

        np.testing.assert_array_equal(selected, np.array([0.1, 0.8]))

    def test_selects_class_one_when_classes_are_one_then_zero(self):
        estimator = SimpleNamespace(classes_=np.array([1, 0]))
        probabilities = np.array([[0.7, 0.3], [0.4, 0.6]])

        selected = positive_class_probabilities(estimator, probabilities)

        np.testing.assert_array_equal(selected, np.array([0.7, 0.4]))

    def test_raises_clear_error_when_class_one_is_missing(self):
        estimator = SimpleNamespace(classes_=np.array([0]))
        probabilities = np.array([[1.0], [1.0]])

        with self.assertRaisesRegex(ValueError, r"Positive class 1 is absent.*\[0\]"):
            positive_class_probabilities(estimator, probabilities)


if __name__ == "__main__":
    unittest.main()