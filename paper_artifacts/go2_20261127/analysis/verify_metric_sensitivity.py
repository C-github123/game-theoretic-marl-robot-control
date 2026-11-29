# Executed by verify_claims.py (shares its namespace: check, in_tex, rows via D, TEX, B, HERE, np, n_ok).
# Checks of the metric definition and of the sensitivity analysis with alternative fall endpoints.
import json as _json

from scipy.stats import mannwhitneyu as _mwu

import gen_metric_sensitivity as _g

# --- definition of the primary metric: denominator = falls + unfinished episodes, no time-limit endings
_all = [r for d in D.values() for r in d.values()]
check("evaluations in the data set", len(_all), 2008, 0)
_unfinished = [int(float(r["episode_count"])) - int(float(r["fall_event_count"])) for r in _all]
check("evaluations with fewer than 512 unfinished episodes", sum(u != 512 for u in _unfinished), 110, 0)
check("largest shortfall from 512 unfinished episodes", 512 - min(_unfinished), 63, 0)
check("no evaluation has more than 512 unfinished episodes", max(_unfinished), 512, 0)
check("episodes that ended at the time limit", sum(float(r["term_timeout_count"]) for r in _all), 0, 0)
in_tex("110 of the 2008 evaluations")

# --- alternative endpoints
_data = _g.load()
_ref = {(t["hypothesis"], t["metric"]): t for t in _json.loads(
    (HERE.parent / "_js2_tmp" / "review_metric" / "alt_metrics_analysis.json").read_text(encoding="utf-8"))["tests"]} \
    if (HERE.parent / "_js2_tmp" / "review_metric" / "alt_metrics_analysis.json").exists() else {}
_cols = [c for c, _, _ in _g.ENDPOINTS]
# the first endpoint must reproduce the primary metric of the main data file
for _grp, _exp in ((_g.V3, "stage2"), (_g.C0, "stage2"), (_g.P0, "stage2"), (_g.C1, "E2")):
    check("alternative-endpoint file reproduces falls per 100 episodes: " + _grp,
          float(np.abs(_g.values(_data, _grp, "low_friction", "falls_per_100_ep") - col(_exp, _grp, "low_friction")).max()), 0, 1e-9)
_p_low, _mw_low = [], []
for _h, _grp in (("H1", _g.C0), ("H3", _g.P0), ("H4", _g.C1)):
    for _c in _cols:
        _a, _b = _g.values(_data, _g.V3, "low_friction", _c), _g.values(_data, _grp, "low_friction", _c)
        _p = permutation_test(_a, _b)["p"]
        _p_low.append(_p)
        _mw_low.append(float(_mwu(_a, _b, alternative="two-sided", method="auto").pvalue))
        if (_h, _c) in _ref:
            check("%s %s: permutation p equals the analysis output" % (_h, _c), _p, _ref[(_h, _c)]["p_permutation"], 1e-12)
check("largest permutation p of H1, H3, H4 over the four endpoints (< 1e-4)", max(_p_low), 5.6e-05, 1e-6)
assert max(_p_low) < 1e-4 and max(_mw_low) < 1e-3, (max(_p_low), max(_mw_low))
print("PASS all 12 low-friction comparisons: permutation p < 1e-4 and Mann-Whitney p < 1e-3")
check("environments with a fall, proposed (%)", _g.values(_data, _g.V3, "low_friction", "fail_30s_pct").mean(), 4.3)
check("environments with a fall, cooperative (%)", _g.values(_data, _g.C0, "low_friction", "fail_30s_pct").mean(), 23.8)
check("time to first fall, proposed (s)", _g.values(_data, _g.V3, "low_friction", "rmst_seconds").mean(), 28.8)
check("time to first fall, cooperative (s)", _g.values(_data, _g.C0, "low_friction", "rmst_seconds").mean(), 23.3)
_fpm = np.sort(_g.values(_data, _g.P0, "low_friction", "falls_per_min"))
check("default configuration: highest falls per robot-minute", _fpm[-1], 19.9)
check("default configuration: second highest falls per robot-minute", _fpm[-2], 9.1)
check("default configuration: third highest falls per robot-minute (at most 1.6)", _fpm[-3], 1.55, 0.005)
assert _fpm[-3] <= 1.6, _fpm[-3]
in_tex("at most $1.6$ for the other ten")
_e = effect_estimates(_g.values(_data, _g.V3, "low_friction", "falls_per_min"), _fpm)
check("H3 falls per robot-minute: difference", _e["difference"], -2.77, 0.005)
check("H3 falls per robot-minute: CI low", _e["ci"][0], -6.52, 0.005)
check("H3 falls per robot-minute: CI high", _e["ci"][1], 0.98, 0.005)
_p2 = [permutation_test(_g.values(_data, _g.V3, "push_x1.5", c), _g.values(_data, _g.C0, "push_x1.5", c))["p"] for c in _cols]
check("H2: smallest p over the four endpoints", min(_p2), 0.17, 0.005)
check("H2: largest p over the four endpoints", max(_p2), 0.82, 0.005)
_p5 = {c: permutation_test(_g.values(_data, _g.V3, "push_x1.5", c), _g.values(_data, _g.C1, "push_x1.5", c))["p"] for c in _cols}
check("H5: p for falls per robot-minute", _p5["falls_per_min"], 0.033, 0.0005)
check("H5: smallest p of the other three endpoints (>= 0.37)", min(v for k, v in _p5.items() if k != "falls_per_min"), 0.371, 0.001)
for _s in ("$4.3\\%$", "$23.8\\%$", "$28.8$~s", "$23.3$~s", "$19.9$ and $9.1$", "$[-6.52,0.98]$", "$p=0.033$",
           "between $0.17$ and $0.82$"):
    in_tex(_s)
