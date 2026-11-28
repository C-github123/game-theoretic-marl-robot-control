# Executed by verify_claims.py (shares its namespace: check, in_tex, in_report, col, lf, pu, tr, D, B, TEX, HERE, np,
# n_ok, V3, C0, permutation_test, effect_estimates, holm).
# Checks of the sign-structure comparison (H6-H9): every number of Section "Sign Structure of the Allocation", of the
# related sentences elsewhere in the manuscript, and of Table tab:sign_structure is recomputed from the per-seed values.
import csv as _csv
import json as _json

_E8 = (("same", "E8_same_sign", "H6"), ("rev", "E8_reversed", "H7"), ("stance", "E8_one_sided", "H8"),
       ("swing", "E8_swing_only", "H9"))
_ref = {t["variant"]: t for t in _json.loads(
    (B / "reports" / "paper_v3_e8_analysis.json").read_text(encoding="utf-8"))["primary"]}
_a = lf("stage2", V3)
_c = lf("stage2", C0)
_t = {}
for _k, _g, _h in _E8:
    _b = lf("E8", _g)
    check("%s %s: number of policies" % (_h, _k), len(_b), 20, 0)
    assert sorted(D[("E8", _g, "low_friction")]) == list(range(201, 221))
    _t[_k] = dict(permutation_test(_a, _b), **effect_estimates(_a, _b))
    _t[_k]["mean"] = float(_b.mean())
    check("%s %s: permutation tail count equals the analysis output" % (_h, _k), _t[_k]["b_extreme"], _ref[_g]["b_extreme"], 0)
    check("%s %s: p equals the analysis output" % (_h, _k), _t[_k]["p"], _ref[_g]["p"], 1e-12)
    assert _ref[_g]["hyp"] == _h
for (_k, _g, _h), _adj in zip(_E8, holm([_t[k]["p"] for k, _, _ in _E8])):
    _t[_k]["holm"] = _adj
    check("%s %s: Holm-4 p equals the analysis output" % (_h, _k), _adj, _ref[_g]["holm4"], 1e-12)
    _t[_k]["supported"] = _adj < 0.05 and _t[_k]["difference"] < 0
    assert _t[_k]["supported"] == _ref[_g]["supported"], _h
in_report("PAPER_V3_E8_REPORT.md", "95374f96211397cac9e52677b459d4f76a3c789828a0ecec7bda1f4e1e020e4c",
          "-0.56 [-4.82, 3.69]", "-18.63 [-26.37, -10.89]", "1.00 [-3.24, 5.24]", "-27.07 [-37.42, -16.73]",
          "2.4e-05 / True", "4e-06 / True", "1 / False / comparable", "All four supported: False",
          "-28.07 [-38.31, -17.84]", "0.000362", "0.00385", "0.975")

# margin of the wording rule: half of the H1 difference
check("comparability margin = half of the H1 difference", abs(_a.mean() - _c.mean()) / 2, 9.38, 0.005)
for _k in ("same", "stance"):
    assert not _t[_k]["supported"] and -9.38 <= _t[_k]["ci"][0] and _t[_k]["ci"][1] <= 9.38, _k
for _k in ("rev", "swing"):
    assert _t[_k]["supported"], _k
print("PASS H7 and H9 supported; H6 and H8 not supported, with intervals inside the margin of +/-9.38")
in_tex("lies within $\\pm9.38$ falls per 100 episodes")

# means, differences, intervals, effect sizes and adjusted p values as written
for _k, _mean, _diff in (("same", 5.0, -0.6), ("rev", 23.1, -18.6), ("stance", 3.4, 1.0), ("swing", 31.5, -27.1)):
    check("%s: low-friction mean" % _k, _t[_k]["mean"], _mean)
    check("%s: difference from the proposed method" % _k, _t[_k]["difference"], _diff)
for _k in ("same", "rev", "stance", "swing"):
    in_tex("$[%.1f,%.1f]$" % tuple(_t[_k]["ci"]))
for _k, _g in (("rev", -1.53), ("swing", -1.68)):
    check("%s: Hedges g" % _k, _t[_k]["g"], _g, 0.005)
    in_tex("$g=%.2f$" % _t[_k]["g"])
check("reversed: Holm p", _t["rev"]["holm"], 2.4e-05, 5e-7)
check("swing only: Holm p", _t["swing"]["holm"], 4.0e-06, 5e-8)
check("same sign: Holm p", _t["same"]["holm"], 1, 0)
check("stance only: Holm p", _t["stance"]["holm"], 1, 0)
for _s in ("$p_{\\mathrm{Holm}}=2.4\\times10^{-5}$", "$p_{\\mathrm{Holm}}=4.0\\times10^{-6}$",
           "(difference $-0.6$, 95\\% CI $[-4.8,3.7]$, $p_{\\mathrm{Holm}}=1$)",
           "(difference $+1.0$, 95\\% CI $[-3.2,5.2]$, $p_{\\mathrm{Holm}}=1$)"):
    in_tex(_s)

# the two groups of allocations
_eff = [_a.mean(), _t["same"]["mean"], _t["stance"]["mean"]]
_ineff = [_c.mean(), _t["rev"]["mean"], _t["swing"]["mean"]]
check("positive stance coefficient: lowest mean", min(_eff), 3.4)
check("positive stance coefficient: highest mean", max(_eff), 5.0)
check("zero or negative stance coefficient: lowest mean", min(_ineff), 23.1)
check("zero or negative stance coefficient: highest mean", max(_ineff), 31.5)
in_tex("average between $3.4$ and $5.0$ falls per 100 episodes")
in_tex("average between $23.1$ and $31.5$")

# exploratory and secondary comparisons quoted in the text
_same, _rev, _stance, _swing = (lf("E8", g) for _, g, _ in (_E8[0], _E8[1], _E8[2], _E8[3]))
check("reversed vs cooperative, low friction: p", permutation_test(_rev, _c)["p"], 0.98, 0.006)
check("swing only vs cooperative, low friction: p", permutation_test(_swing, _c)["p"], 0.14, 0.005)
check("same sign vs cooperative: difference", _same.mean() - _c.mean(), -18.2)
check("stance only vs cooperative: difference", _stance.mean() - _c.mean(), -19.8)
_pc = [permutation_test(_same, _c)["p"], permutation_test(_stance, _c)["p"]]
assert max(_pc) <= 3.0e-06 + 1e-9, _pc
print("PASS same sign and stance only vs cooperative: p <= 3e-6", _pc)
in_tex("(differences $-18.2$ and $-19.8$, $p\\le3\\times10^{-6}$, secondary comparisons, unadjusted)")
in_tex("($p=0.98$ and $p=0.14$, secondary comparisons of the plan, unadjusted)")
check("stance only vs swing only: difference", _stance.mean() - _swing.mean(), -28.1)
check("stance only vs swing only: p", permutation_test(_stance, _swing)["p"], 1e-06, 5e-8)
in_tex("(difference $-28.1$, $p=1\\times10^{-6}$, a secondary comparison of the plan)")

# pushes
_pa = pu("stage2", V3)
check("push: swing only mean", pu("E8", "E8_swing_only").mean(), 80.8)
check("push: proposed mean", _pa.mean(), 43.4)
check("push: swing only vs proposed, p", permutation_test(_pa, pu("E8", "E8_swing_only"))["p"], 3.6e-04, 5e-6)
check("push: swing only vs cooperative, p", permutation_test(pu("E8", "E8_swing_only"), pu("stage2", C0))["p"], 0.004, 0.0005)
_pp = [permutation_test(_pa, pu("E8", g))["p"] for g in ("E8_same_sign", "E8_reversed", "E8_one_sided")]
assert min(_pp) >= 0.365, _pp
print("PASS push: same sign, reversed and stance only vs proposed, p >= 0.37", ["%.3f" % p for p in _pp])
for _s in ("($80.8$ against $43.4$ falls per 100 episodes, unadjusted $p=3.6\\times10^{-4}$)", "($p=0.004$)", "($p\\ge0.37$)"):
    in_tex(_s)

# nominal ground and tracking error
_nominal_falls = {g: int(round(col("E8", g, "nominal", "fall_event_count").sum())) for _, g, _ in _E8}
check("nominal: falls of the swing-only policies", _nominal_falls["E8_swing_only"], 1, 0)
check("nominal: swing-only policies with a fall", float((col("E8", "E8_swing_only", "nominal", "fall_event_count") > 0).sum()), 1, 0)
check("nominal: falls of the other three allocations", sum(v for g, v in _nominal_falls.items() if g != "E8_swing_only"), 0, 0)
_six = [("stage2", V3), ("stage2", C0)] + [("E8", g) for _, g, _ in _E8]
for _cond, _best, _written in (("nominal", ("stage2", V3), 0.031), ("low_friction", ("E8", "E8_one_sided"), 0.047),
                               ("push_x1.5", ("E8", "E8_one_sided"), 0.222)):
    _ev = {g: col(g[0], g[1], _cond, "velocity_tracking_error").mean() for g in _six}
    assert min(_ev, key=_ev.get) == _best, (_cond, _ev)
    check("tracking error, %s: lowest of the six allocations" % _cond, _ev[_best], _written, 0.0006)
check("tracking error, nominal: same sign", tr("E8", "E8_same_sign").mean(), 0.037, 0.0006)
check("tracking error, nominal: stance only", tr("E8", "E8_one_sided").mean(), 0.037, 0.0006)
check("tracking error, low friction: proposed", tr("stage2", V3, "low_friction").mean(), 0.068, 0.0006)
check("tracking error, push: proposed", tr("stage2", V3, "push_x1.5").mean(), 0.262, 0.0006)
for _s in ("($0.031$~m/s, against $0.037$ for the same-sign and the stance-only allocation)",
           "($0.047$ against $0.068$~m/s for the proposed allocation)", "($0.222$ against $0.262$~m/s)"):
    in_tex(_s)

# fall causes
def _count(group, key):
    return int(round(col("E8", group, "low_friction", key).sum()))


for _g, _falls, _contact in (("E8_same_sign", 587, 42), ("E8_one_sided", 412, 47), ("E8_reversed", 3693, 1001)):
    check("fall causes %s: falls" % _g, _count(_g, "term_fall_count"), _falls, 0)
    check("fall causes %s: base contact" % _g, _count(_g, "term_contact_count"), _contact, 0)
    assert _count(_g, "term_fall_count") == _count(_g, "fall_event_count")
check("fall causes swing only: falls", _count("E8_swing_only", "term_fall_count"), 9727, 0)
check("fall causes swing only: roll-overs",
      _count("E8_swing_only", "term_negative_roll_count") + _count("E8_swing_only", "term_positive_roll_count"), 9312, 0)
in_tex("587 and 412 falls, of which 42 and 47 involved base contact")
in_tex("recorded 3693 falls, 1001 of them with base contact")
in_tex("and the swing-only policies 9727, of which 9312 were roll-overs")

# the three other fall endpoints (alt_metrics_per_seed.csv)
_alt = {}
with (HERE / "alt_metrics_per_seed.csv").open(newline="", encoding="utf-8") as _stream:
    for _r in _csv.DictReader(_stream):
        _alt.setdefault((_r["group"], _r["scenario"]), {})[int(_r["seed"])] = _r


def _endpoint(group, key):
    d = _alt[(group, "low_friction")]
    x = np.array([float(d[s][key]) for s in sorted(d)])
    return 100.0 * (1.0 - x) if key == "success_30s" else x


for _, _g, _ in _E8:
    check("alternative-endpoint file reproduces falls per 100 episodes: " + _g,
          float(np.abs(_endpoint(_g, "falls_per_100_ep") - lf("E8", _g)).max()), 0, 1e-9)
_keys = ("falls_per_min", "success_30s", "rmst_seconds")
_p_ns = [permutation_test(_endpoint(V3, k), _endpoint(g, k))["p"] for g in ("E8_same_sign", "E8_one_sided") for k in _keys]
_p_sig = [permutation_test(_endpoint(V3, k), _endpoint(g, k))["p"] for g in ("E8_reversed", "E8_swing_only") for k in _keys]
check("other endpoints, same sign and stance only: smallest p", min(_p_ns), 0.61, 0.005)
check("other endpoints, same sign and stance only: largest p", max(_p_ns), 0.88, 0.005)
check("other endpoints, reversed and swing only: largest p (<= 1.3e-5)", max(_p_sig), 1.3e-05, 5e-7)
for _g in ("E8_reversed", "E8_swing_only"):
    for _k in _keys:
        _d = _endpoint(V3, _k).mean() - _endpoint(_g, _k).mean()
        assert (_d > 0) if _k == "rmst_seconds" else (_d < 0), (_g, _k)
in_tex("($p$ between $0.61$ and $0.88$)")
in_tex("($p\\le1.3\\times10^{-5}$)")

# table rows: differences, intervals, g and adjusted p equal the recomputed values
for _k, _g, _h in _E8:
    _cell = " & %s & " % _h
    _rows = [ln for ln in TEX.splitlines() if _cell in ln and ln.rstrip().endswith("\\\\")]
    assert len(_rows) == 1, (_h, _rows)
    _want = "$%.1f$ & $[%.1f,\\,%.1f]$ & $%.2f$" % (_t[_k]["difference"], _t[_k]["ci"][0], _t[_k]["ci"][1], _t[_k]["g"])
    assert _want in _rows[0], (_h, _want, _rows[0])
    n_ok += 1
print("PASS sign-structure table: differences, intervals and g of H6-H9 equal the recomputed values")

# abstract, highlights and the realized coefficients of the 80 runs
in_tex("gave comparable fall rates (3.4 and 5.0)")
in_tex("gave no reduction (31.5 and 23.1)")
_hl = (HERE.parent / "submission" / "highlights.txt").read_text(encoding="utf-8")
assert "(3.4 and 5.0)" in _hl and "from 23.2 to 4.4" in _hl
n_ok += 1
_export = HERE.parent / "_js2_tmp" / "e8" / "results" / "e8_export.json"
if _export.exists():
    _want = {"E8_same_sign": (1.0, 1.0), "E8_reversed": (-1.0, 1.0), "E8_one_sided": (2.0, 0.0), "E8_swing_only": (0.0, -2.0)}
    _runs = _json.loads(_export.read_text(encoding="utf-8"))["coefs"]
    check("sign-structure runs with recorded coefficients", len(_runs), 80, 0)
    for _r in _runs:
        assert (_r["q_stance_coef"], _r["q_swing_coef"]) == _want[_r["variant"]], _r["variant"]
        assert (_r["kappa"], _r["sigma_rp"], _r["w_pose_angvel"], _r["q_scale"], _r["q_clip"]) == (0.5, 0.4, 0.25, 0.0015, 0.03)
        assert _r["max_iterations"] == 3000
    print("PASS all 80 runs: realized coefficients as planned, signal parameters of the selected configuration")
