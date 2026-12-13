"""Small, deterministic checks requiring no study records."""

import unittest

import numpy as np
import pandas as pd

from annotation import TASKS, build_user_prompt
from baselines import compare
from inference import bootstrap_weights, holm, values
from screening import calibrated_tp, evaluate, flag, make_weights
from selection import CANON, KEYS, RULES, vector


class TestAnalysis(unittest.TestCase):
    def test_prompts(self):
        for task in TASKS:
            prompt = build_user_prompt("Test example.", task)
            self.assertIn("Test example.", prompt)
            self.assertNotIn("{label_set}", prompt)

    def test_paired_binary(self):
        data = pd.DataFrame(
            dict(
                row_id=["a", "b", "c"],
                gold=["TRUE", "FALSE", "TRUE"],
                majority_verdict=["MOSTLY_TRUE:3;FALSE:2", "UNSUBSTANTIATED", "TRUE"],
                summary_verdict=["TRUE", "UNPROVEN", ""],
            )
        )
        scores = compare(data)
        for s in scores.values():
            self.assertEqual(s["n"], 2)
            self.assertEqual(s["macro_f1"], 1)

    def test_indicators(self):
        self.assertEqual(len(RULES), 448)
        self.assertEqual(len(KEYS), 43)
        row = vector(True, "unknown", ["none"], ["Tyrant"], False, [1, 1, 2], ["Doubt"])
        self.assertEqual([row[k] for k in CANON], [1, 0, 0, 1, 0, 1, 1])
        self.assertFalse(flag("custom17_high5", {"high_level_categories": ["None"]}))

    def test_tied_quota(self):
        counts = np.array([[4.0, 4.0]])
        positive = np.array([[2.0, 2.0]])
        tp = calibrated_tp(2 * counts, 2 * positive, counts, positive, np.array([2.0]))
        self.assertAlmostEqual(tp[0], 1.0)

    def test_screening(self):
        lang = np.repeat(["en", "de"], 40)
        y = np.tile([False, True], 40)
        x = np.tile(y[:, None], (1, 7))
        weights = make_weights(y, lang, 10, 42)
        scores, _, _ = evaluate(x, y, lang, [y.astype(int) * 4], weights, repeats=2)
        np.testing.assert_allclose(scores[0], [0.5, 1, 1, 1, 1])

    def test_paired_phi(self):
        x = np.tile(np.array([0.0, 0.0, 1.0, 1.0])[:, None, None], (1, 3, 7))
        y = np.array([[0, 4, 0], [0, 4, 4], [4, 0, 0], [4, 0, 4]])
        result = values(x, y, np.full(4, 0.25))
        np.testing.assert_allclose(result[0, 0, 0], [1, -1, 0])
        meta = pd.DataFrame(
            dict(
                language=["de", "de", "en", "en"],
                platform_family="X",
                month=1,
                weight_to_dense_non_tiktok=[2, 2, 1, 1],
            )
        )
        weights = bootstrap_weights(meta, 20, 7)
        np.testing.assert_allclose(weights[:, :2].sum(1), 2 / 3)

    def test_holm(self):
        result = holm(pd.DataFrame({"p": [0.04, 0.01, 0.03]}))
        np.testing.assert_allclose(result.p_holm, [0.06, 0.03, 0.06])


if __name__ == "__main__":
    unittest.main()
