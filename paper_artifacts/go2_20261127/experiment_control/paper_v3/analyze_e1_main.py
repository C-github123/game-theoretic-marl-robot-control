"""E1 (main evaluation): run the ORIGINAL _analysis/analyze_evaluation.py unchanged except that V3 (paper_v3 seeds 1-8,
same evaluator & code hash) is added as the reference method (METHODS[0]); the 8 original methods are compared to it.
Validation asserts of the original script apply to V3 too. Output: _paper_v3/e1_main_analysis/ (new directory)."""
from pathlib import Path
import sys
sys.path.insert(0, "/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_analysis")

ANALYSIS = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_analysis")
OUT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/e1_main_analysis")
V3 = "V3_wide_angvel_kappa"
source = (ANALYSIS / "analyze_evaluation.py").read_text()
subs = (
    ('METHODS=("proposed_zero_sum",', 'METHODS=("%s","proposed_zero_sum",' % V3),
    ('run=HERE.parent/method/("seed_%d"%seed)',
     'run=(Path("/data/xiuze_xia/jingwen/paper_v3_runs")/method if method=="%s" else HERE.parent/method)/("seed_%%d"%%seed)' % V3),
    ('result["group"]==method', 'result["group"]==("proposed_zero_sum" if method=="%s" else method)' % V3),
    ("assert len(validation)==256", "assert len(validation)==288"),
    ("paths=plots(summary,groups,figures)", "paths={}  # E1: original 8-colour plots not applicable to 9 methods"),
    ('expected_pairs={"proposed_zero_sum":(1.,-1.),', 'expected_pairs={"%s":(1.,-1.),"proposed_zero_sum":(1.,-1.),' % V3),
)
for before, after in subs:
    assert source.count(before) == 1, before
    source = source.replace(before, after)
scope = dict(__name__="e1_main", __file__=str(ANALYSIS / "analyze_evaluation.py"))
sys.argv = ["analyze_evaluation.py", "--output", str(OUT)]
exec(compile(source, scope["__file__"], "exec"), scope)
scope["main"]()
