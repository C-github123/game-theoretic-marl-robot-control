"""Local re-implementation of the statistics used by the analysis reports (same algorithm and random seeds).

Used to (a) fill the confidence intervals and effect sizes of the tables from the per-seed values instead of copying
rounded numbers, and (b) recompute the permutation p values independently in verify_claims.py.
"""
import math
from itertools import combinations

import numpy as np
from scipy.special import gammaln
from scipy.stats import t as student_t


def samples(x):
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 1 and x.size >= 2 and np.isfinite(x).all()
    return x


def effect_estimates(a, b):
    """Difference of means (a minus b), Welch 95% CI with Satterthwaite df, Hedges g with the exact correction."""
    a, b = samples(a), samples(b)
    na, nb = len(a), len(b)
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    difference = float(a.mean() - b.mean())
    variance = va / na + vb / nb
    if variance == 0:
        interval = [difference, difference]
    else:
        df = variance ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        margin = float(student_t.ppf(0.975, df)) * math.sqrt(variance)
        interval = [difference - margin, difference + margin]
    pooled_df = na + nb - 2
    pooled_sd = math.sqrt(((na - 1) * va + (nb - 1) * vb) / pooled_df)
    correction = float(math.exp(gammaln(pooled_df / 2) - 0.5 * math.log(pooled_df / 2) - gammaln((pooled_df - 1) / 2)))
    return dict(difference=difference, ci=interval, g=correction * difference / pooled_sd if pooled_sd else None,
                mean_a=float(a.mean()), mean_b=float(b.mean()), sd_a=math.sqrt(va), sd_b=math.sqrt(vb))


def permutation_test(a, b, permutations=1000000, seed=20261122, batch_size=2048):
    """Two-sided Monte Carlo label-permutation test of the difference in means, p = (b + 1) / (B + 1)."""
    a, b = samples(a), samples(b)
    values = np.concatenate((a, b))
    observed = float(a.mean() - b.mean())
    tolerance = 100 * np.finfo(np.float64).eps * max(1.0, abs(observed), float(np.abs(values).max()))
    rng = np.random.default_rng(seed)
    total, extreme = float(values.sum()), 0
    for offset in range(0, permutations, batch_size):
        count = min(batch_size, permutations - offset)
        indices = rng.permuted(np.broadcast_to(np.arange(len(values)), (count, len(values))), axis=1)
        first_sum = values[indices[:, :len(a)]].sum(axis=1)
        differences = first_sum / len(a) - (total - first_sum) / len(b)
        extreme += int(np.count_nonzero(np.abs(differences) >= abs(observed) - tolerance))
    return dict(difference=observed, b_extreme=extreme, B=permutations, p=(extreme + 1) / (permutations + 1))


def exact_permutation_test(a, b):
    """Two-sided exact test over all relabelings (used by the eight-seed benchmark: C(16, 8) = 12870)."""
    a, b = samples(a), samples(b)
    values = np.concatenate((a, b))
    observed = abs(float(a.mean() - b.mean()))
    tolerance = 100 * np.finfo(np.float64).eps * max(1.0, observed, float(np.abs(values).max()))
    total, n, extreme, count = float(values.sum()), len(values), 0, 0
    for idx in combinations(range(n), len(a)):
        s = float(values[list(idx)].sum())
        extreme += abs(s / len(a) - (total - s) / len(b)) >= observed - tolerance
        count += 1
    return dict(p=extreme / count, relabelings=count)


def holm(ps):
    order, adjusted, running = np.argsort(ps), [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted
