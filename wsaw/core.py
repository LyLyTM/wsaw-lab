"""Exact finite-horizon weakly self-avoiding walk (WSAW) on Z.

A path is s_0=0, s_1, ..., s_n with steps +-1.  Four penalty statistics
are tracked for every path:

  I  vertex self-intersections  sum_x C(l_x, 2),  l_x = vertex local time
  J  edge self-intersections    sum_e C(m_e, 2),  m_e = edge local time
  R  revisits                    #{j>=1 : s_j visited before} = n+1-#distinct
  B  immediate backtracks        #{j : step_j = -step_{j-1}}

For a penalty statistic K and parameter r in (0, 1] the finite-horizon
WSAW measure is P_{n,r}(path) proportional to r^{K(path)}; r=1 is simple
random walk and smaller r penalises self-intersection more.  All counts
are exact integers and all expectations exact Fractions: paths are
enumerated once and aggregated by (I, J, R, B, |s_n|), so every r is then
evaluated from the same census.
"""
from collections import Counter, defaultdict
from fractions import Fraction

STAT_NAMES = ("vertex pairs I", "edge pairs J", "revisits R", "backtracks B")
_CACHE = {}


def aggregate(n):
    """Counter {(I, J, R, B, |s_n|): number of paths} over all 2^n paths."""
    if n in _CACHE:
        return _CACHE[n]
    counts = Counter()

    def rec(step, pos, local, edges, i_stat, j_stat, r_stat, b_stat, last):
        if step == n:
            counts[(i_stat, j_stat, r_stat, b_stat, abs(pos))] += 1
            return
        for d in (1, -1):
            nxt = pos + d
            e = pos if pos < nxt else nxt  # left endpoint keys the edge
            lv = local.get(nxt, 0)
            ev = edges.get(e, 0)
            local[nxt] = lv + 1
            edges[e] = ev + 1
            rec(step + 1, nxt, local, edges, i_stat + lv, j_stat + ev,
                r_stat + (1 if lv > 0 else 0),
                b_stat + (1 if last is not None and d == -last else 0), d)
            if lv == 0:
                del local[nxt]
            else:
                local[nxt] = lv
            if ev == 0:
                del edges[e]
            else:
                edges[e] = ev

    rec(0, 0, {0: 1}, {}, 0, 0, 0, 0, None)
    _CACHE[n] = counts
    return counts


def rich_paths(n):
    """One record per path with profile-level detail (small n only).

    Keys: end, I, J, distinct, max_local, range, sum_l2,
    edge_profile (ordered edge local times across the visited interval),
    edge_multiset (sorted edge local times).
    """
    rows = []

    def rec(step, pos, local, edges, i_stat, j_stat):
        if step == n:
            lo, hi = min(local), max(local)
            rows.append({
                "end": pos, "I": i_stat, "J": j_stat,
                "distinct": len(local), "max_local": max(local.values()),
                "range": hi - lo,
                "sum_l2": sum(v * v for v in local.values()),
                "edge_profile": tuple(edges.get(e, 0) for e in range(lo, hi)),
                "edge_multiset": tuple(sorted(edges.values())),
            })
            return
        for d in (1, -1):
            nxt = pos + d
            e = pos if pos < nxt else nxt
            lv = local.get(nxt, 0)
            ev = edges.get(e, 0)
            local[nxt] = lv + 1
            edges[e] = ev + 1
            rec(step + 1, nxt, local, edges, i_stat + lv, j_stat + ev)
            if lv == 0:
                del local[nxt]
            else:
                local[nxt] = lv
            if ev == 0:
                del edges[e]
            else:
                edges[e] = ev

    rec(0, 0, {0: 1}, {}, 0, 0)
    return rows


def _int_weights(counts, stat, r):
    """Integer weights proportional to r^{key[stat]} (r = p/q):
    v * p^k * q^(kmax-k).  Avoids huge Fraction powers."""
    kmax = max(key[stat] for key in counts)
    p, q = r.numerator, r.denominator
    p_pow = [p ** k for k in range(kmax + 1)]
    q_pow = [q ** k for k in range(kmax + 1)]
    return [(key, v * p_pow[key[stat]] * q_pow[kmax - key[stat]])
            for key, v in counts.items()]


def expect(counts, stat, r, func):
    """Exact E[func(key)] under weights r^{key[stat]}."""
    weighted = _int_weights(counts, stat, r)
    z = sum(w for _, w in weighted)
    return Fraction(sum(w * func(key) for key, w in weighted), z)


def distribution(counts, stat, r):
    """Exact { |s_n| : probability } under weights r^{key[stat]}."""
    weighted = _int_weights(counts, stat, r)
    z = sum(w for _, w in weighted)
    dist = defaultdict(int)
    for key, w in weighted:
        dist[key[4]] += w
    return {x: Fraction(w, z) for x, w in sorted(dist.items())}


def mean_abs(counts, stat, r):
    return expect(counts, stat, r, lambda k: k[4])


def speed(n, stat, r):
    """Finite-horizon escape speed E|s_n| / n, exact."""
    return mean_abs(aggregate(n), stat, r) / n


def tail(counts, stat, r, k):
    """Exact P(|s_n| >= k)."""
    return sum(p for x, p in distribution(counts, stat, r).items() if x >= k)


def covariance_abs_stat(counts, stat, r):
    """Cov(|s_n|, K); equals d E|s_n| / d log r exactly."""
    ex = mean_abs(counts, stat, r)
    ek = expect(counts, stat, r, lambda k: k[stat])
    exk = expect(counts, stat, r, lambda k: k[4] * k[stat])
    return exk - ex * ek


def conditional_means(counts, stat):
    """[(k, #paths with K=k, E[|s_n| | K=k] as Fraction)] sorted by k."""
    by = defaultdict(lambda: [0, 0])
    for key, v in counts.items():
        by[key[stat]][0] += v
        by[key[stat]][1] += v * key[4]
    return [(k, by[k][0], Fraction(by[k][1], by[k][0])) for k in sorted(by)]


def speed_float(counts, stat, r, n):
    z = s = 0.0
    for key, v in counts.items():
        w = v * r ** key[stat]
        z += w
        s += w * key[4]
    return s / z / n


def threshold_r(n, stat, target=0.5):
    """Float bisection: r where finite-horizon speed crosses target."""
    counts = aggregate(n)
    lo, hi = 1e-12, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if speed_float(counts, stat, mid, n) >= target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
