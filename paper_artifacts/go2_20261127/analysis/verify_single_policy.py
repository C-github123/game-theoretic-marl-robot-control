# Executed by verify_claims.py (shares its namespace). Checks of the matched single-policy baseline (H10, experiment E9).
import json as _json

_ref = _json.loads((B / "reports" / "paper_v3_e9_analysis.json").read_text(encoding="utf-8"))
_G = ("E9", "E9_single_matched")
_a, _s, _c = lf("stage2", V3), lf(*_G), lf("stage2", C0)
assert sorted(D[("E9", "E9_single_matched", "low_friction")]) == list(range(201, 221))
_t = dict(permutation_test(_a, _s), **effect_estimates(_a, _s))
check("H10: permutation tail count equals the analysis output", _t["b_extreme"], _ref["primary"]["b_extreme"], 0)
check("H10: p", _t["p"], 0.025, 0.0005)
check("H10: single-policy mean", _s.mean(), 12.6)
check("H10: single-policy SD", _s.std(ddof=1), 14.0)
check("H10: difference", _t["difference"], -8.2)
check("H10: Hedges g", _t["g"], -0.72, 0.005)
assert _t["p"] < 0.05 and _t["difference"] < 0
in_tex("$12.6\\pm14.0$")
in_tex("$[%.1f,%.1f]$" % tuple(_t["ci"]))
in_tex("$g=%.2f$" % _t["g"])
in_tex("$p=0.025$")
in_report("PAPER_V3_E9_REPORT.md", "286693cde53fdde583b682e5bd406f9d003cb49abc4ef4dcdeac49a026c99d59",
          "-8.152 [-15.352, -0.953]", "0.0247 | True", "2.98e-08", "actor 389682, critic 387625")
check("H10 difference less than half of the H1 difference", abs(_t["difference"]) / abs(_a.mean() - _c.mean()), 0.43, 0.07)

# other endpoints
_alt = {}
for _r in csv.DictReader((HERE / "alt_metrics_per_seed.csv").open(newline="", encoding="utf-8")):
    _alt.setdefault((_r["group"], _r["scenario"]), {})[int(_r["seed"])] = _r


def _ep(group, key):
    d = _alt[(group, "low_friction")]
    x = np.array([float(d[s][key]) for s in sorted(d)])
    return 100.0 * (1.0 - x) if key == "success_30s" else x


check("E9 alternative-endpoint file reproduces falls per 100 episodes",
      float(np.abs(_ep("E9_single_matched", "falls_per_100_ep") - _s).max()), 0, 1e-9)
_p = [permutation_test(_ep(V3, k), _ep("E9_single_matched", k))["p"] for k in ("falls_per_min", "success_30s", "rmst_seconds")]
check("H10 other endpoints: smallest p", min(_p), 0.026, 0.0005)
check("H10 other endpoints: largest p", max(_p), 0.029, 0.0005)
in_tex("between $0.026$ and $0.029$, secondary")

# cooperative vs single policy, pushes, nominal, tracking, fall causes
_e = effect_estimates(_c, _s)
check("cooperative minus single policy", _e["difference"], 10.6)
check("cooperative vs single policy: p", permutation_test(_c, _s)["p"], 0.017, 0.0005)
in_tex("difference $10.6$, 95\\%% CI $[%.1f,%.1f]$, $p=0.017$" % tuple(_e["ci"]))
check("single policy, push mean", pu(*_G).mean(), 50.0)
check("single policy vs proposed, push: p", permutation_test(pu("stage2", V3), pu(*_G))["p"], 0.56, 0.005)
check("single policy, nominal falls", col("E9", "E9_single_matched", "nominal", "fall_event_count").sum(), 0, 0)
check("single policy, nominal tracking", tr(*_G).mean(), 0.043, 0.0006)
check("single policy, low-friction tracking", tr(*_G, "low_friction").mean(), 0.177, 0.0006)
check("single policy, low-friction falls (total)", col("E9", "E9_single_matched", "low_friction", "term_fall_count").sum(), 1833, 0)
check("single policy, low-friction base-contact falls", col("E9", "E9_single_matched", "low_friction", "term_contact_count").sum(), 11, 0)
for _s_ in ("(11\nof its 1833 falls)", "$0.043$~m/s on\nnominal ground and $0.177$~m/s", "389{,}682", "12.6 times per 100 episodes ($p=0.025$)",
            "(12.6 against 4.4 falls per 100 episodes)"):
    in_tex(_s_)
_runs = _json.loads((HERE.parent / "_js2_tmp" / "e9" / "results" / "e9_export.json").read_text(encoding="utf-8"))["coefs"] \
    if (HERE.parent / "_js2_tmp" / "e9" / "results" / "e9_export.json").exists() else []
for _r in _runs:
    assert _r["e9_config.json"]["hidden_dims"] == [744, 372, 186] and _r["e9_config.json"]["method"] == "single_agent_ppo"
    assert _r["e9_config.json"]["expected_parameters"]["actor"] == 389682
if _runs:
    check("single-policy runs with recorded configuration", len(_runs), 20, 0)
