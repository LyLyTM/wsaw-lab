"""Eight exact tables for finite-horizon WSAW on Z. Run: python3 -m benchmarks.bench"""
import time
from collections import defaultdict
from fractions import Fraction

from wsaw.core import (STAT_NAMES, aggregate, conditional_means, distribution,
                       covariance_abs_stat, expect, mean_abs, rich_paths,
                       speed, tail, threshold_r)

R_GRID = [Fraction(1), Fraction(19, 20), Fraction(9, 10), Fraction(4, 5),
          Fraction(3, 4), Fraction(2, 3), Fraction(1, 2), Fraction(1, 3),
          Fraction(1, 4), Fraction(1, 10), Fraction(1, 20), Fraction(1, 100)]


def f(x, nd=4):
    return f"{float(x):.{nd}f}"


def table1():
    print("== 1. Finite-horizon speed E|s_n|/n, vertex-pair penalty ==")
    for n in (8, 12, 16, 20):
        row = [f(speed(n, 0, r)) for r in
               (Fraction(1), Fraction(9, 10), Fraction(3, 4), Fraction(1, 2),
                Fraction(1, 4), Fraction(1, 10), Fraction(1, 100))]
        print(f"n={n:2d} r=1,.9,.75,.5,.25,.1,.01: " + " ".join(row))
    print("slope of E|s_n| between n=12,16,20 (speed extrapolation):")
    for r in (Fraction(9, 10), Fraction(3, 4), Fraction(1, 2),
              Fraction(1, 4), Fraction(1, 10)):
        vals = [float(mean_abs(aggregate(n), 0, r)) for n in (12, 16, 20)]
        print(f" r={float(r):.2f} E|s_n|={[round(v,2) for v in vals]} "
              f"slopes={(vals[1]-vals[0])/4:.3f},{(vals[2]-vals[1])/4:.3f}")


def table2():
    print("== 2. Monotonicity census: mean, every tail, covariance sign ==")
    checks = viol_mean = viol_tail = viol_cov = 0
    for n in range(2, 21):
        counts = aggregate(n)
        for stat in range(4):
            prev_mean = prev_tails = None
            for r in R_GRID:  # r decreasing = penalty increasing
                mean = mean_abs(counts, stat, r)
                dist = distribution(counts, stat, r)
                tails = [sum(p for x, p in dist.items() if x >= k)
                         for k in range(n + 1)]
                if prev_mean is not None:
                    checks += 1
                    viol_mean += mean < prev_mean
                    viol_tail += any(a < b for a, b in zip(tails, prev_tails))
                prev_mean, prev_tails = mean, tails
                viol_cov += covariance_abs_stat(counts, stat, r) > 0
    print(f"n=2..20, 4 penalties, {len(R_GRID)} r values: {checks} adjacent "
          f"comparisons, mean violations {viol_mean}, tail (stochastic "
          f"dominance) violations {viol_tail}, Cov(|s_n|,K)>0 count {viol_cov}")


def table3():
    print("== 3. Four penalties compared: speed at n=8,12,16,20 ==")
    for stat in range(4):
        for r in (Fraction(9, 10), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)):
            row = [f(speed(n, stat, r)) for n in (8, 12, 16, 20)]
            print(f"{STAT_NAMES[stat]:16s} r={float(r):.2f}: " + " ".join(row))


def table4():
    print("== 4. Threshold r*(n): finite-horizon speed = 1/2 ==")
    for stat in range(4):
        row = [f"{threshold_r(n, stat):.4f}" for n in (8, 12, 16, 20)]
        print(f"{STAT_NAMES[stat]:16s} n=8,12,16,20: " + " ".join(row))


def table5():
    print("== 5. Conditional mean E[|s_n| | K=k] monotonicity in k (n=18) ==")
    counts = aggregate(18)
    for stat in range(4):
        seq = conditional_means(counts, stat)
        viol = sum(1 for a, b in zip(seq, seq[1:]) if b[2] > a[2])
        print(f"{STAT_NAMES[stat]:16s} k=0..{seq[-1][0]}, non-monotone "
              f"steps {viol}/{len(seq)-1}; first values "
              + " ".join(f"{float(m):.2f}" for _, _, m in seq[:6]))
    seq = conditional_means(aggregate(20), 0)
    print("n=20 vertex pairs: (I, #paths, E|s_n||I) head: "
          + ", ".join(f"({k},{c},{float(m):.2f})" for k, c, m in seq[:8]))


def table6():
    print("== 6. Edge local time profile vs endpoint / vertex penalty (n=14) ==")
    rows = rich_paths(14)
    by_profile = defaultdict(list)
    by_multiset = defaultdict(set)
    for row in rows:
        by_profile[row["edge_profile"]].append(row)
        by_multiset[row["edge_multiset"]].add(row["I"])
    amb_x = sum(1 for v in by_profile.values()
                if len({abs(r['end']) for r in v}) > 1)
    amb_i = [p for p, v in by_profile.items() if len({r['I'] for r in v}) > 1]
    amb_closed = all({r['end'] for r in by_profile[p]} == {0} for p in amb_i)
    spread = sum(1 for v in by_multiset.values() if len(v) > 1)
    print(f"{len(rows)} paths, {len(by_profile)} ordered edge profiles, "
          f"max trails per profile {max(len(v) for v in by_profile.values())}")
    print(f"profiles with ambiguous |s_n|: {amb_x}; ambiguous I: {len(amb_i)} "
          f"(all closed trails s_n=0: {amb_closed})")
    print(f"edge multisets: {len(by_multiset)}, with I spread >0: {spread}, "
          f"max I spread {max(max(v)-min(v) for v in by_multiset.values())}")


def table7():
    print("== 7. Local-time observables under vertex penalty (n=14) ==")
    rows = rich_paths(14)
    for r in (Fraction(1), Fraction(3, 4), Fraction(1, 2), Fraction(1, 4)):
        z = sum(r ** row["I"] for row in rows)

        def e(func):
            return sum(r ** row["I"] * func(row) for row in rows) / z

        print(f"r={float(r):.2f} E|s_n|={f(e(lambda x: abs(x['end'])),2)} "
              f"range={f(e(lambda x: x['range']),2)} "
              f"distinct={f(e(lambda x: x['distinct']),2)} "
              f"max_local={f(e(lambda x: x['max_local']),2)} "
              f"E[I]={f(e(lambda x: x['I']),2)} E[J]={f(e(lambda x: x['J']),2)}")


def table8():
    print("== 8. Tails and covariance at n=20, vertex penalty ==")
    counts = aggregate(20)
    for k in (4, 8, 12, 16, 20):
        row = [f(tail(counts, 0, r, k)) for r in
               (Fraction(1), Fraction(9, 10), Fraction(3, 4), Fraction(1, 2),
                Fraction(1, 4), Fraction(1, 10))]
        print(f"P(|s_20|>={k:2d}) r=1,.9,.75,.5,.25,.1: " + " ".join(row))
    for r in (Fraction(1), Fraction(9, 10), Fraction(3, 4), Fraction(1, 2),
              Fraction(1, 4), Fraction(1, 10), Fraction(1, 100)):
        print(f"r={float(r):.2f} E|s_20|={f(mean_abs(counts,0,r),3)} "
              f"E[I]={f(expect(counts,0,r,lambda k:k[0]),3)} "
              f"Cov(|s_20|,I)={f(covariance_abs_stat(counts,0,r),3)}")


if __name__ == "__main__":
    t0 = time.time()
    for table in (table1, table2, table3, table4, table5, table6, table7, table8):
        table()
    print(f"total {time.time()-t0:.1f}s")
