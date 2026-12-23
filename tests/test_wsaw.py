import unittest
from collections import defaultdict
from fractions import Fraction

from wsaw.core import (aggregate, conditional_means, covariance_abs_stat,
                       expect, mean_abs, rich_paths, speed, tail,
                       threshold_r)


class TestCensus(unittest.TestCase):
    def test_total_paths(self):
        for n in range(0, 13):
            self.assertEqual(sum(aggregate(n).values()), 2 ** n)

    def test_only_monotone_paths_have_zero_penalty(self):
        for n in (4, 8, 11):
            for stat in range(4):
                zero = sum(v for k, v in aggregate(n).items() if k[stat] == 0)
                self.assertEqual(zero, 2)

    def test_srw_mean_abs_small(self):
        # r=1 is simple random walk: E|s_2|=1, E|s_4|=3/2 exactly.
        self.assertEqual(mean_abs(aggregate(2), 0, Fraction(1)), 1)
        self.assertEqual(mean_abs(aggregate(4), 0, Fraction(1)), Fraction(3, 2))

    def test_parity(self):
        for key in aggregate(9):
            self.assertEqual(key[4] % 2, 1)

    def test_sum_l2_identity(self):
        # sum_x l_x^2 = n+1+2I, so penalising sum l_x^2 with parameter q
        # is the same family as penalising I with r=q^2.
        for row in rich_paths(10):
            self.assertEqual(row["sum_l2"], 11 + 2 * row["I"])

    def test_revisits_identity(self):
        for row in rich_paths(10):
            revisits = 11 - row["distinct"]
            self.assertGreaterEqual(revisits, 0)


class TestMonotonicity(unittest.TestCase):
    R = [Fraction(1), Fraction(9, 10), Fraction(3, 4), Fraction(1, 2),
         Fraction(1, 4), Fraction(1, 10)]

    def test_mean_monotone_in_penalty(self):
        for n in (6, 10, 14):
            for stat in range(4):
                means = [mean_abs(aggregate(n), stat, r) for r in self.R]
                self.assertEqual(means, sorted(means))

    def test_stochastic_dominance(self):
        n = 12
        for stat in range(4):
            prev = None
            for r in self.R:
                tails = [tail(aggregate(n), stat, r, k) for k in range(n + 1)]
                if prev is not None:
                    self.assertTrue(all(a >= b for a, b in zip(tails, prev)))
                prev = tails

    def test_covariance_nonpositive(self):
        for stat in range(4):
            for r in self.R:
                self.assertLessEqual(
                    covariance_abs_stat(aggregate(12), stat, r), 0)

    def test_derivative_identity(self):
        # d E|s_n| / d log r = Cov(|s_n|, K), checked as exact polynomial
        # identity at r=1/2 via formal derivative of numerator/denominator.
        counts, stat, r = aggregate(10), 0, Fraction(1, 2)
        z = sum(v * r ** k[stat] for k, v in counts.items())
        dz = sum(v * k[stat] * r ** k[stat] for k, v in counts.items())  # r Z'
        s = sum(v * k[4] * r ** k[stat] for k, v in counts.items())
        ds = sum(v * k[4] * k[stat] * r ** k[stat] for k, v in counts.items())
        deriv = (ds * z - s * dz) / z ** 2
        self.assertEqual(deriv, covariance_abs_stat(counts, stat, r))

    def test_speed_increases_with_penalty_n20(self):
        speeds = [speed(20, 0, r) for r in self.R]
        self.assertEqual(speeds, sorted(speeds))
        self.assertLess(speeds[0], Fraction(1, 5))
        self.assertGreater(speeds[-1], Fraction(19, 20))


class TestPenalties(unittest.TestCase):
    def test_backtrack_speed_decays_with_n(self):
        r = Fraction(1, 2)
        speeds = [speed(n, 3, r) for n in (8, 12, 16, 20)]
        self.assertEqual(speeds, sorted(speeds, reverse=True))

    def test_revisit_threshold_near_half(self):
        for n in (12, 16, 20):
            self.assertAlmostEqual(threshold_r(n, 2), 0.5, delta=0.02)

    def test_backtrack_threshold_collapses(self):
        self.assertLess(threshold_r(20, 3), threshold_r(8, 3) / 2)

    def test_vertex_threshold_rises_with_n(self):
        vals = [threshold_r(n, 0) for n in (8, 12, 16, 20)]
        self.assertEqual(vals, sorted(vals))

    def test_conditional_revisit_backtrack_monotone(self):
        for stat in (2, 3):
            seq = conditional_means(aggregate(14), stat)
            means = [m for _, _, m in seq]
            self.assertEqual(means, sorted(means, reverse=True))

    def test_conditional_vertex_not_monotone(self):
        seq = conditional_means(aggregate(14), 0)
        means = [m for _, _, m in seq]
        self.assertTrue(any(b > a for a, b in zip(means, means[1:])))


class TestProfiles(unittest.TestCase):
    def test_ordered_edge_profile_fixes_abs_end(self):
        by = defaultdict(set)
        for row in rich_paths(12):
            by[row["edge_profile"]].add(abs(row["end"]))
        self.assertTrue(all(len(v) == 1 for v in by.values()))

    def test_profile_I_ambiguity_only_closed(self):
        by = defaultdict(list)
        for row in rich_paths(12):
            by[row["edge_profile"]].append(row)
        for rows in by.values():
            if len({r["I"] for r in rows}) > 1:
                self.assertEqual({r["end"] for r in rows}, {0})

    def test_expectation_of_penalty_decreases(self):
        vals = [expect(aggregate(14), 0, r, lambda k: k[0])
                for r in (Fraction(1), Fraction(1, 2), Fraction(1, 10))]
        self.assertEqual(vals, sorted(vals, reverse=True))


if __name__ == "__main__":
    unittest.main()
