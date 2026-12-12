import math
import unittest
from dataclasses import replace

from summary import Run, Sample, compare, metrics, outstanding, percentile, summarize


class BenchmarkSummary(unittest.TestCase):
    def test_tail_ranks_round_up(self):
        times = list(range(1, 202))
        self.assertEqual([percentile(times, p) for p in (0.50, 0.95, 0.99)], [101, 191, 199])
        self.assertTrue(math.isnan(percentile([], 0.5)))

    def test_ramp_and_drain_boundaries(self):
        samples = [
            Sample(0, 1, 0, 321, -10, 25, 4, 3, 80, 40, None),
            Sample(1, 1, 0, 322, -5, -4, None, 0, 0, 0, "busy"),
            Sample(1, 2, 1, 323, 0, 75, 12, 0, 120, 120, None),
            Sample(2, 1, 0, 324, 25, 50, None, 0, 0, 0, "busy"),
            Sample(0, 2, 1, 325, 50, 115, 21, 5, 120, 40, None),
        ]
        run = Run(("calls", 3, 1), "magda", 42, 100, {}, samples)
        self.assertEqual(outstanding(run), "2.0/2.0/2.0/1.0")
        # Ramp deliveries count towards throughput. Only starts in [0, 100) enter TTFA.
        self.assertEqual(
            summarize(run).split(),
            ["calls", "3", "2", "12.00", "21.00", "21.00", "2.00", "1", "5.00", "1", "1", "1", "2.0/2.0/2.0/1.0", "+0.04"],
        )

    def test_speech_from_a_ramp_can_reduce_the_backlog(self):
        ramp = Sample(0, 1, 0, 42, -50, 40, 35, 0, 320, 160, None)
        failed = Sample(1, 1, 1, 43, 0, 20, None, 0, 80, 80, "failed")
        run = Run(("steady", 2, 1), "magda", 42, 1000, {}, [ramp, failed])
        self.assertEqual(metrics(run).backlog_change_s, -0.16)

    def test_comparison_includes_ramp_failures_and_excludes_failed_audio(self):
        success = Sample(0, 1, 0, 42, 0, 60, 10, 0, 120, 60, None)
        failure = replace(success, start_ms=-10, error="busy", stall_ms=1)
        before = Run(("calls", 2, 1), "magda", 42, 100, {}, [success, failure])
        after = replace(before, samples=[replace(success, ttfa_ms=8, delivered_ms=90)])
        self.assertEqual(compare(before, after).split(), ["calls", "2", "-20.0%", "-20.0%", "-20.0%", "+50.0%", "1->0", "1->0"])
        self.assertEqual(compare(replace(before, samples=[]), after).split()[2:6], ["n/a"] * 4)

    def test_comparison_rejects_different_workloads(self):
        run = Run(("busy", 64, 15), "magda", 42, 15_000, {}, [])
        for other in (replace(run, seed=7), replace(run, voice="best"), replace(run, plan=("calls", 64, 15))):
            with self.assertRaises(ValueError):
                compare(run, other)


if __name__ == "__main__":
    unittest.main()
