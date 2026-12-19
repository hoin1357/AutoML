"""Public, invented timing-only fixtures with no project data or workflow."""
from dataclasses import replace
import unittest

from scripts import archival_rolling_windows as windows


class FixedHistoryTests(unittest.TestCase):
    def setUp(self):
        self.archive = tuple(windows.ArchiveTiming((n, 1), (n + 1, 1)) for n in range(1, 31))
        self.plan = windows.WindowPlan(history_count=8, validation_count=6, window_count=3,
                                      minimum_train=5, minimum_validation=4)

    def build(self, **changes):
        options = dict(earlier=self.archive, plan=self.plan, original_later_start=(33, 1),
                       current=lambda: True, enabled=True)
        options.update(changes)
        return windows.fixed_history_windows(**options)

    def test_immediate_fixed_history_strict_training_cut_and_no_validation_overlap(self):
        output = self.build()
        self.assertEqual(output.unused_trailing_origins, 4)
        self.assertEqual(tuple(w.train_indices for w in output.windows),
                         (tuple(range(0, 7)), tuple(range(6, 13)), tuple(range(12, 19))))
        self.assertEqual(tuple(w.validation_indices for w in output.windows),
                         (tuple(range(8, 13)), tuple(range(14, 19)), tuple(range(20, 25))))
        self.assertTrue(all(w.train_targets_purged == w.validation_targets_outside == 1
                            for w in output.windows))
        self.assertNotIn("validation_indices", repr(output))

    def test_future_targets_endpoint_disagreement_is_not_guessed(self):
        edited = list(self.archive)
        edited[12] = windows.ArchiveTiming((13, 2), (14, 2))
        # Last validation origin (14,1), next origin (15,1). No authorization
        # chooses whether (14,2) should be accepted in the preceding block.
        with self.assertRaises(windows.BoundaryAmbiguous) as fault:
            self.build(earlier=tuple(edited))
        self.assertEqual(fault.exception.differing_counts, (1, 0, 0))

    def test_original_cut_and_unproved_timing_fail_before_result(self):
        wrong = (self.archive[::-1], self.archive[:5] + (self.archive[4],) + self.archive[6:],
                 self.archive[:-1] + (replace(self.archive[-1], target=(33, 1)),),
                 self.archive[:-1] + (replace(self.archive[-1], target=(31, True)),))
        for rows in wrong:
            with self.subTest(rows=len(rows)), self.assertRaisesRegex(ValueError, "unproven_original_earlier_order"):
                self.build(earlier=rows)

    def test_mechanical_minima_no_default_authorization_and_cancellation(self):
        with self.assertRaisesRegex(ValueError, "insufficient_geometry_after_purge"):
            self.build(plan=replace(self.plan, minimum_train=8))
        with self.assertRaisesRegex(ValueError, "invalid_geometry_sizes"):
            self.build(plan=replace(self.plan, window_count=True))
        with self.assertRaisesRegex(ValueError, "geometry_disabled"):
            windows.fixed_history_windows(self.archive, self.plan, original_later_start=(33, 1),
                                         current=lambda: self.fail("disabled path checked scope"))
        checks = 0

        def revoked():
            nonlocal checks
            checks += 1
            return checks < 35

        with self.assertRaisesRegex(ValueError, "geometry_inactive"):
            self.build(current=revoked)
        self.assertEqual(checks, 35)


if __name__ == "__main__":
    unittest.main()
