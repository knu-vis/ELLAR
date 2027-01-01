"""CPU regression tests for the NumPy-only temporal evaluation module.

Run with python tests/test_metrics/test_temporal_proposal_numpy_compat.py -v.
Import the standalone module by path so training dependencies are not required.
"""
import importlib.util
from pathlib import Path
import unittest
import warnings

import numpy as np


def load_accuracy():
    module_path = (Path(__file__).resolve().parents[2] /
                   'mmaction/core/evaluation/accuracy.py')
    spec = importlib.util.spec_from_file_location('accuracy', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


accuracy = load_accuracy()


class TemporalProposalNumpyCompatibilityTest(unittest.TestCase):

    def evaluate(self, gt, proposals, total, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('error', DeprecationWarning)
            return accuracy.average_recall_at_avg_proposals(
                gt, proposals, total, **kwargs)

    def test_ranked_partial_matches_and_empty_video(self):
        gt = {'a': np.array([[0, 4], [8, 12]]),
              'b': np.array([[4, 8]])}
        # Deliberately unordered: exact match has higher proposal score.
        proposals = {'a': np.array([[8, 10, .1], [0, 4, .9]]),
                     'b': np.empty((0, 3))}
        recall, avg, x, auc = self.evaluate(
            gt, proposals, 2, temporal_iou_thresholds=np.array([.5, .75]))

        # Exactly one of three ground truths is retrieved at the 50% budget;
        # the half-overlap proposal adds one only at the 0.5 IoU threshold.
        expected = np.zeros((2, 100))
        expected[:, 49:] = 1 / 3
        expected[0, -1] = 2 / 3
        np.testing.assert_allclose(recall, expected)
        np.testing.assert_allclose(avg, expected.mean(axis=0))
        np.testing.assert_allclose(x, np.arange(1, 101) / 100)
        # 49 equal intervals + the two adjacent steps (trapezoid weights).
        self.assertAlmostEqual(auc, 49 / 3 + 1 / 6 + 5 / 12)

    def test_all_misses(self):
        gt = {'a': np.array([[0, 1]])}
        proposals = {'a': np.array([[2, 3, 1], [4, 5, .5]])}
        recall, avg, x, auc = self.evaluate(gt, proposals, 2)
        np.testing.assert_array_equal(recall, np.zeros((10, 100)))
        np.testing.assert_array_equal(avg, np.zeros(100))
        np.testing.assert_allclose(x, np.arange(1, 101) / 50)
        self.assertEqual(auc, 0)

    def test_exact_top_proposal_and_constant_recall(self):
        gt = {'a': np.array([[0, 1]])}
        proposals = {'a': np.array([[i, i + 1, 1 / (i + 1)]
                                    for i in range(100)])}
        recall, avg, x, auc = self.evaluate(gt, proposals, 100)
        np.testing.assert_array_equal(recall, np.ones((10, 100)))
        np.testing.assert_array_equal(avg, np.ones(100))
        np.testing.assert_allclose(x, np.arange(1, 101))
        self.assertAlmostEqual(auc, 99.0)

    def test_pairwise_iou_reference(self):
        targets = np.array([[0, 4], [8, 12]])
        candidates = np.array([[0, 4], [8, 10], [5, 6]])
        result = accuracy.pairwise_temporal_iou(candidates, targets)
        np.testing.assert_array_equal(result, [[1, 0, 0], [0, .5, 0]])


if __name__ == '__main__':
    unittest.main()
