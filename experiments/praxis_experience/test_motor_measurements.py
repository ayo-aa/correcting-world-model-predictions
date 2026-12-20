"""Check public measurements against independently recomputed archive totals."""

import shutil
import tempfile
import unittest
from pathlib import Path

import motor_measurements as motor
import numpy as np

DATA = Path(__file__).resolve().parents[2] / "measurements/praxis/motor"


class PublicMotorMeasurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = motor.analyze(DATA)

    def test_complete_panel_and_reference_cutoffs(self):
        values, goals, layouts = motor.load(DATA)
        self.assertEqual(values.shape, (648, 7, 2, 9, 3))
        np.testing.assert_array_equal(
            np.bincount(goals[:, :6].ravel(), minlength=108), np.full(108, 36)
        )
        self.assertEqual(sum(r["reference_success"] for r in layouts), 79)
        self.assertEqual(
            sum(r["reference_cutoff_tick"] < r["task_deadline_tick"] for r in layouts),
            74,
        )

    def test_independent_endpoint_totals(self):
        expected = {
            "original": (2147, 2080, 1821),
            "local": (2451, 2416, 2160),
            "learned": (2441, 2404, 2144),
            "scales": (2433, 2391, 2132),
            "local_fixed": (2287, 2240, 1992),
            "learned_fixed": (2445, 2408, 2115),
            "scales_fixed": (2400, 2362, 2076),
            "wait": (2429, 2384, 2124),
            "wait001": (2457, 2416, 2160),
            "replaced": (2438, 2397, 2136),
            "replaced_fixed": (2326, 2291, 2001),
        }
        for method, totals in expected.items():
            for endpoint, total in zip(motor.ENDPOINTS, totals, strict=True):
                row = self.report["effects"][endpoint]["exact"]["totals"][method]
                self.assertEqual((row["total"], row["trials"]), (total, 3888))
                self.assertEqual(
                    sum(r["total"] for r in row["by_task"].values()), total
                )
                self.assertTrue(
                    all(r["trials"] == 432 for r in row["by_task"].values())
                )

    def test_matched_replacement_and_fixed_comparisons(self):
        comparisons = self.report["effects"]["success"]["exact"]["comparisons"]
        for key, wins, losses in (
            ("learned_minus_original", 533, 239),
            ("learned_minus_replaced", 176, 173),
            ("learned_minus_local", 170, 180),
            ("learned_fixed_minus_local_fixed", 353, 195),
            ("learned_fixed_minus_replaced_fixed", 318, 199),
        ):
            row = comparisons[key]
            self.assertEqual((row["wins"], row["losses"]), (wins, losses))
            self.assertAlmostEqual(row["mean"], (wins - losses) / 3888)
        row = comparisons["learned_minus_original"]
        np.testing.assert_allclose(
            row["ci95"], [0.06095679012345679, 0.09002057613168725], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            row["crossed_ci95"],
            [0.04468828442767865, 0.10754722022670772],
            rtol=0,
            atol=1e-12,
        )
        self.assertEqual(row["crossed_valid"], 20000)

    def test_independent_task_success_counts(self):
        expected = {
            "block_in_bowl": (351, 411),
            "block_in_small_bowl": (189, 209),
            "block_out_of_bowl": (359, 378),
            "color_block_in_bowl": (261, 315),
            "two_blocks_in_bowl": (137, 147),
            "stack_block": (352, 410),
            "stack_color_blocks": (256, 262),
            "stack_small_block": (178, 216),
            "stack_three_blocks": (64, 93),
        }
        totals = self.report["effects"]["success"]["exact"]["totals"]
        for task, counts in expected.items():
            for method, count in zip(("original", "learned"), counts, strict=True):
                row = totals[method]["by_task"][task]
                self.assertEqual((row["total"], row["trials"]), (count, 432))
                self.assertAlmostEqual(row["mean"], count / 432)

    def test_shared_ordinary_query_denominator(self):
        group = self.report["effects"]["success"]["ordinary"]
        self.assertEqual(group["n"], 648)
        self.assertTrue(group["both_histories"])
        self.assertEqual(group["totals"]["original"]["total"], 948)
        self.assertEqual(group["totals"]["learned"]["total"], 886)
        self.assertEqual(group["totals"]["learned"]["trials"], 1296)
        row = group["comparisons"]["learned_minus_original"]
        self.assertEqual(
            (row["wins"], row["losses"], row["n"], row["blocks"]), (27, 89, 648, 648)
        )
        np.testing.assert_allclose(
            row["crossed_ci95"],
            [-0.09565960409346552, 0.0007582374030365189],
            rtol=0,
            atol=1e-12,
        )
        self.assertEqual(
            group["totals"]["learned"]["by_task"]["two_blocks_in_bowl"]["total"], 60
        )

    def test_reference_feasibility_split(self):
        self.assertEqual(
            self.report["reference"]["feasibility"],
            {
                "0": dict(trials=1044, original=77, learned=83, wins=49, losses=43),
                "1": dict(
                    trials=2844, original=2070, learned=2358, wins=484, losses=196
                ),
            },
        )

    def test_duplicate_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            shutil.copyfile(DATA / "layouts.csv", folder / "layouts.csv")
            lines = (DATA / "outcomes.csv").read_text().splitlines()
            lines[-1] = lines[1]
            (folder / "outcomes.csv").write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                motor.load(folder)


if __name__ == "__main__":
    unittest.main()
