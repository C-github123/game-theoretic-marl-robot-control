"""Statistics functions used by every analysis script of the reported experiments.

Verbatim excerpt (samples, permutation_test, effect_estimates, holm_two) of the analysis module that the plans call
the confirm_lowfric_v1 analysis implementation. Only the import lines were added.
"""
import math

import numpy as np
from scipy.special import gammaln
from scipy.stats import t


def samples(values):
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 1 and values.size >= 2 and np.isfinite(values).all()
    return values


def permutation_test(a, b, permutations=1000000, seed=20261119, batch_size=2048):
    a, b = samples(a), samples(b)
    values = np.concatenate((a, b))
    observed = float(a.mean() - b.mean())
    tolerance = 100 * np.finfo(np.float64).eps * max(1.0, abs(observed), float(np.abs(values).max()))
    rng = np.random.default_rng(seed)
    total, extreme = float(values.sum()), 0
    for offset in range(0, permutations, batch_size):
        count = min(batch_size, permutations - offset)
        # permuted, unlike permutation(axis=1), shuffles each row independently.
        indices = rng.permuted(np.broadcast_to(np.arange(len(values)), (count, len(values))), axis=1)
        first_sum = values[indices[:, :len(a)]].sum(axis=1)
        differences = first_sum / len(a) - (total - first_sum) / len(b)
        extreme += int(np.count_nonzero(np.abs(differences) >= abs(observed) - tolerance))
    return dict(difference=observed, b_extreme=extreme, B=permutations,
                p=(extreme + 1) / (permutations + 1), seed=seed,
                two_sided=True, numeric_tie_tolerance=tolerance)


def effect_estimates(a, b):
    a, b = samples(a), samples(b)
    na, nb = len(a), len(b)
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    difference = float(a.mean() - b.mean())
    variance = va / na + vb / nb
    if variance == 0:
        df, se, interval = None, 0.0, [difference, difference]
    else:
        df = variance ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        se = math.sqrt(variance)
        margin = float(t.ppf(0.975, df)) * se
        interval = [difference - margin, difference + margin]
    pooled_df = na + nb - 2
    pooled_sd = math.sqrt(((na - 1) * va + (nb - 1) * vb) / pooled_df)
    correction = float(math.exp(gammaln(pooled_df / 2) - 0.5 * math.log(pooled_df / 2)
                                - gammaln((pooled_df - 1) / 2)))
    return dict(n_proposed=na, n_comparator=nb, proposed_mean=float(a.mean()), comparator_mean=float(b.mean()),
                proposed_sd=math.sqrt(va), comparator_sd=math.sqrt(vb), difference=difference,
                welch_ci95=interval, welch_df=df, welch_se=se, pooled_sd=pooled_sd,
                hedges_g=correction * difference / pooled_sd if pooled_sd else None,
                hedges_correction_J=correction, hedges_df=pooled_df)


def holm_two(pvalues):
    assert len(pvalues) == 2 and all(0 <= p <= 1 for p in pvalues)
    order = sorted(range(2), key=lambda i: pvalues[i])
    adjusted = [None, None]
    adjusted[order[0]] = min(1.0, 2 * pvalues[order[0]])
    adjusted[order[1]] = min(1.0, max(adjusted[order[0]], pvalues[order[1]]))
    return adjusted
