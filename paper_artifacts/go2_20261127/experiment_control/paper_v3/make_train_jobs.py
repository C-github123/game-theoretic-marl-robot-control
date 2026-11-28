"""Build the registered paper_v3 training job list (order: E2 1x interleaved with E1, rest of E2 1x, E2 3x, E4)."""
import json
from pathlib import Path

C = Path(__file__).resolve().parent
S = Path("/data/xiuze_xia/jingwen/paper_v3_runs")
PY = "/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python"
H = "2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2"
METHOD = {"C0_pose_1x": "cooperative", "C0_pose_3x": "cooperative"}
e1 = [("E1", "V3_wide_angvel_kappa", s) for s in range(1, 9)]
e2 = [("E2", "C0_pose_1x", s) for s in range(201, 221)]
order = []
for i in range(8):
    order += [e2[i], e1[i]]
order += e2[8:]
order += [("E2x3", "C0_pose_3x", s) for s in range(201, 211)]
for s in range(201, 211):
    order += [("E4a", v, s) for v in ("A_sigma", "A_angvel", "A_kappa")]
for s in range(201, 206):
    order += [("E4s", v, s) for v in ("S_sig03", "S_sig05", "S_k03", "S_k07")]
S.mkdir(exist_ok=True)
(C / "training").mkdir(exist_ok=True)
jobs = []
for exp, v, s in order:
    (S / v).mkdir(exist_ok=True)
    link = C / "training" / v
    if not link.is_symlink():
        link.symlink_to(S / v)
    physical = S / v / ("seed_%d" % s)
    jobs.append(dict(id="train_%s_%d" % (v, s), experiment=exp, variant=v, seed=s, run_dir=str(physical),
                     done=str(physical / "RUN_COMPLETE.json"),
                     command=[PY, "-B", str(C / "launcher.py"), "--variant", v,
                              "--method", METHOD.get(v, "proposed_zero_sum"), "--seed", str(s),
                              "--run-dir", str(link / ("seed_%d" % s)), "--iterations", "3000",
                              "--num-envs", "4096", "--expected-code-hash", H]))
assert len({j["id"] for j in jobs}) == len(jobs)
(C / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
print(len(jobs), jobs[0]["id"], jobs[1]["id"], jobs[-1]["id"])
