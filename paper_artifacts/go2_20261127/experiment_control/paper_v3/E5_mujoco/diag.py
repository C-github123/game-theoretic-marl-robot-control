"""Port-debugging diagnostics for E5 (not part of the comparison). Prints steady-state gait stats under
several simulator-side variants for one checkpoint. Policy is never modified."""
import sys, json
import numpy as np, torch, mujoco
sys.path.insert(0, "/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_paper_v3/E5_mujoco")
import run_mujoco as R

torch.set_num_threads(1)
run_dir = sys.argv[1]
variants = sys.argv[2].split(",")
pol = R.Policy(run_dir)


def make(variant):
    sim_dt = dec = None
    if "dt001" in variant:
        sim_dt, dec = 0.001, 20
    env = R.Go2MuJoCo(pol.cfg["environment"], "nominal", sim_dt, dec)
    m = env.m
    if "nopassive" in variant:
        for j in R.JOINTS:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            a = m.jnt_dofadr[jid]
            m.dof_damping[a] = 0.0; m.dof_armature[a] = 0.0; m.dof_frictionloss[a] = 0.0
    if "mu1" in variant:
        for g in env.foot_geoms:
            m.geom_friction[g, 0] = 1.0
    return env


for v in variants:
    env = make(v)
    rng = np.random.default_rng(5000)
    env.commands[:] = (0.5, 0, 0)
    env.reset(rng)
    zs, vxs, wzs, sat, taus, ok = [], [], [], [], [], True
    if "stand" in v:
        for k in range(150):
            env.step(torch.zeros(1, 12), torch.zeros(1, 12))
        print(v, "stand z=%.4f dof=%s" % (env.d.qpos[2], np.round(env.dof_pos, 3).tolist()), flush=True)
        continue
    for k in range(750):
        a_sw, a_st = pol.act(env.obs_swing, env.obs_stance)
        info = env.step(a_sw, a_st)
        if info["fall"]:
            ok = False; break
        if k >= 250:
            zs.append(env.d.qpos[2]); vxs.append(env.base_lin_vel[0]); wzs.append(env.base_ang_vel[2])
            q, qd = env.dof_pos, env.dof_vel
            tau = env.kp * (env.actions[0].numpy() * 0.25 + env.default - q) - env.kd * qd
            sat.append(np.mean(np.abs(tau) >= env.torque_limits - 1e-6)); taus.append(np.abs(tau))
    print(json.dumps(dict(variant=v, ok=ok, z=float(np.mean(zs)) if zs else None, vx=float(np.mean(vxs)) if vxs else None,
                          wz=float(np.mean(wzs)) if wzs else None, sat_frac=float(np.mean(sat)) if sat else None,
                          mean_abs_tau=np.round(np.mean(taus, 0), 2).tolist() if taus else None,
                          act_mean=np.round(env.actions[0].numpy(), 2).tolist())), flush=True)
