"""E1 (supplement): run the ORIGINAL _analysis/supplement/analyze.py with V3 (paper_v3 seeds 1-8, same supplement
evaluator/protocol/source freeze) added as the reference method; the 8 original methods are compared to it.
All original validation asserts apply to V3. Family sizes scale from 7 to 8 comparators (global 672->768,
primary 42->48). Output: _paper_v3/e1_supp_analysis/ (new directory); the supplement directory is not written."""
import copy
from pathlib import Path
import sys

SUPP = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_analysis/supplement")
OUT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/e1_supp_analysis")
V3 = "V3_wide_angvel_kappa"
V3ROOT = Path("/data/xiuze_xia/jingwen/paper_v3_runs") / V3
sys.path.insert(0, str(SUPP))


def e1_plan(plan):
    extra = []
    for job in plan["formal"]:
        if job["method"] == "proposed_zero_sum":
            new = copy.deepcopy(job)
            new["method"] = V3
            new["output"] = str(V3ROOT / ("seed_%d" % job["seed"]) / "eval_supplement" / job["condition"])
            extra.append(new)
    assert len(extra) == 48
    plan = dict(plan)
    plan["formal"] = extra + list(plan["formal"])
    return plan


source = (SUPP / "analyze.py").read_text()
G = '("proposed_zero_sum" if job["method"]=="%s" else job["method"])' % V3
subs = (
    ('protocol=verify_protocol();verify_evaluation_source()',
     'protocol=verify_protocol();verify_evaluation_source();protocol["methods"]=["%s"]+list(protocol["methods"])' % V3),
    ('plan=read_json(HERE/"plan.json")', 'plan=E1_PLAN(read_json(HERE/"plan.json"))'),
    ('assert not (HERE/"seed_metrics.csv").exists() and not (HERE/"figs").exists()', 'OUT.mkdir(parents=True,exist_ok=False)'),
    ('marker=read_json(RUNS/job["method"]/("seed_%d"%job["seed"])/"RUN_COMPLETE.json")',
     'marker=read_json((V3ROOT if job["method"]=="%s" else RUNS/job["method"])/("seed_%%d"%%job["seed"])/"RUN_COMPLETE.json")' % V3),
    ('assert r["group"]==job["method"]', 'assert r["group"]==' + G),
    ("assert len(validations)==384 and len(seed_rows)==6528", "assert len(validations)==432 and len(seed_rows)==6528*432//384"),
    ('a,b=groups[("proposed_zero_sum",condition,metric)]', 'a,b=groups[("%s",condition,metric)]' % V3),
    ('reference="proposed_zero_sum"', 'reference="%s"' % V3),
    ('(("registered_hypothesis","global",672),("primary","primary",42))', '(("registered_hypothesis","global",768),("primary","primary",48))'),
    ('path=RUNS/method/("seed_%d"%seed)/"eval/push_disturbance"',
     'path=(V3ROOT if method=="%s" else RUNS/method)/("seed_%%d"%%seed)/"eval/push_disturbance"' % V3),
    ('figures=make_plots(protocol,groups,summary,intensity,reason_rows,HERE/"figs")', 'figures=[]'),
    ('write_csv(HERE/name,rows)', 'write_csv(OUT/name,rows)'),
    ('write_json(HERE/"statistics_manifest.json"', 'write_json(OUT/"statistics_manifest.json"'),
)
for before, after in subs:
    assert source.count(before) == 1, before
    source = source.replace(before, after)
scope = dict(__name__="e1_supp", __file__=str(SUPP / "analyze.py"), E1_PLAN=e1_plan, OUT=OUT, V3ROOT=V3ROOT)
sys.argv = ["analyze.py"]
exec(compile(source, scope["__file__"], "exec"), scope)
scope["main"]()
