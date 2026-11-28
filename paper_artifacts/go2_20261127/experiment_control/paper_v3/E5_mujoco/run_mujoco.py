"""E5: MuJoCo sim-to-sim transfer runner for the Go2 MAPPO / PPO policies.

Mirrors (by reading, not importing) the frozen training source
  runs/unified_retrain/_control/20261113_coefficient_fix/snapshot/unified_retrain_src
    legged_gym/envs/base/legged_robot.py  (step / post_physics_step / reset / PD / termination)
    legged_gym/envs/go2/go2_env.py        (gait clock, phase masks)
    legged_gym/envs/go2/go2_env_mappo.py  (54-d local obs, action routing w/ smoothing window)
    legged_gym/envs/go2/go2_env_ppo.py    (PPO: obs = stance-mask obs, direct actions)
and the frozen evaluator runs/unified_retrain/_confirm_lowfric_v1/eval_snapshot/scripts/unified_eval.py
(checkpoint loading; model.act_inference = deterministic actor mean; no observation normalizer exists
 in these policies -- the checkpoint's prog_rms/pose_rms are *reward* normalizers and do not affect actions).

CPU only. Headless. Writes nothing except the --out file(s).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch
import mujoco

SNAP = ("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_control/"
        "20261113_coefficient_fix/snapshot/unified_retrain_src")
MJCF_SCENE = "/data/xiuze_xia/jingwen/unitree_mujoco/unitree_robots/go2/scene.xml"

# ---------------- constants read from the frozen training config (unified_config.json is checked) ------
JOINTS = ["FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
          "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
          "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
          "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"]  # Isaac DOF order (URDF depth-first)
URDF_EFFORT = {"hip": 23.7, "thigh": 23.7, "calf": 35.55}     # go2.urdf <limit effort=...>
CANONICAL_LEGS = ("FL", "FR", "RL", "RR")
FOOT_PHASE_OFFSET = np.array([0.0, 0.5, 0.5, 0.0], dtype=np.float32)  # FL,FR,RL,RR (trot: FL+RR=0, FR+RL=0.5)
DOF_LEG_IDS = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=torch.long)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------
class Policy:
    """Restores the actor(s) exactly as unified_eval.py does (strict load into the frozen classes)."""

    def __init__(self, run_dir, iteration=3000):
        self.run_dir = run_dir
        self.cfg = json.load(open(os.path.join(run_dir, "unified_config.json")))
        complete = json.load(open(os.path.join(run_dir, "RUN_COMPLETE.json")))
        ckpt = os.path.join(run_dir, "model_%d.pt" % iteration)
        self.ckpt_sha = sha256(ckpt)
        if complete["checkpoint_sha256"] != self.ckpt_sha or complete["iteration"] != iteration:
            raise ValueError("Checkpoint does not match completion marker")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["iter"] != iteration or state.get("controller_mode") != "analytic_kl_v1":
            raise ValueError("Unexpected checkpoint iteration or learning-rate controller")
        self.method = self.cfg["method"]
        pcfg = self.cfg["training"]["policy"]
        if self.method == "single_agent_ppo":
            mod = _load_module("frozen_actor_critic", os.path.join(SNAP, "rsl_rl/modules/actor_critic.py"))
            self.model = mod.ActorCritic(54, 54, 12, **pcfg)
        elif self.method == "masq_baseline":
            raise ValueError("MASQ not part of E5")
        else:
            mod = _load_module("frozen_maac", os.path.join(SNAP, "rsl_rl_marl/modules/multi_agent_actor_critic.py"))
            self.model = mod.MultiAgentActorCritic(54, 54, 12, **pcfg)
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.eval()
        self.multi = self.method != "single_agent_ppo"

    @torch.no_grad()
    def act(self, obs_swing, obs_stance):
        if self.multi:
            out = self.model.act_inference({"swing": obs_swing, "stance": obs_stance})
            return out["swing"], out["stance"]
        a = self.model.act_inference(obs_stance)  # GO2RobotPPO.get_observations -> obs_stance_buf
        return a, a


# ------------------------------------------------------------------------------------------------
class Go2MuJoCo:
    def __init__(self, env_cfg, friction="nominal", sim_dt=None, decimation=None):
        e = env_cfg
        self.sim_dt = float(e["sim"]["dt"]) if sim_dt is None else sim_dt
        self.decimation = int(e["control"]["decimation"]) if decimation is None else decimation
        self.dt = float(e["control"]["decimation"]) * float(e["sim"]["dt"])  # policy dt (0.02)
        assert abs(self.sim_dt * self.decimation - self.dt) < 1e-12
        self.kp = float(e["control"]["stiffness"]["joint"])
        self.kd = float(e["control"]["damping"]["joint"])
        self.action_scale = float(e["control"]["action_scale"])
        self.clip_actions = float(e["normalization"]["clip_actions"])
        self.clip_obs = float(e["normalization"]["clip_observations"])
        s = e["normalization"]["obs_scales"]
        self.s_lin, self.s_ang, self.s_dpos, self.s_dvel = s["lin_vel"], s["ang_vel"], s["dof_pos"], s["dof_vel"]
        self.commands_scale = np.array([s["lin_vel"], s["lin_vel"], s["ang_vel"]], dtype=np.float32)
        self.period = float(e["rewards"]["gait_period"])
        self.threshold = float(e["rewards"]["stance_phase_threshold"])
        self.window = float(e["mappo"]["action_smoothing_phase_window"])
        dja = e["init_state"]["default_joint_angles"]
        self.default = np.array([dja[j] for j in JOINTS], dtype=np.float64)
        self.init_pos = np.array(e["init_state"]["pos"], dtype=np.float64)
        assert e["init_state"]["rot"] == [0.0, 0.0, 0.0, 1.0]
        self.torque_limits = np.array([URDF_EFFORT[j.split("_")[1]] for j in JOINTS])
        assert e["asset"]["terminate_after_contacts_on"] == ["base"]

        m = mujoco.MjModel.from_xml_path(MJCF_SCENE)
        m.opt.timestep = self.sim_dt
        # Stock scene.xml contains a staircase / obstacle boxes on the +x axis. Disable every world
        # geom except the floor plane so the test is flat ground (Isaac training: mesh_type=plane).
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0 and g != self.floor:
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0
                m.geom_rgba[g, 3] = 0.0
        self.qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS])
        self.vadr = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINTS])
        act_of_joint = {}
        for a in range(m.nu):
            act_of_joint[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0])] = a
        self.act_idx = np.array([act_of_joint[j] for j in JOINTS])
        base_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        coll = [g for g in range(m.ngeom) if m.geom_bodyid[g] == base_body and (m.geom_contype[g] or m.geom_conaffinity[g])]
        # Isaac: Head_upper/Head_lower are separate (dont_collapse) links, so only the trunk box is "base".
        self.base_trunk_geom = [g for g in coll if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        self.base_head_geoms = [g for g in coll if g not in self.base_trunk_geom]
        assert len(self.base_trunk_geom) == 1
        self.robot_coll_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in CANONICAL_LEGS]
        self.friction = friction
        if friction == "low":
            # Sliding coefficient (geom_friction[:,0]) := 0.30 on the floor and on every robot collision geom.
            # MuJoCo contact friction: geom with higher `priority` wins (feet have priority=1), otherwise
            # element-wise max of the two geoms. Hence every robot-floor contact gets sliding mu = 0.30.
            for g in [self.floor] + self.robot_coll_geoms:
                m.geom_friction[g, 0] = 0.30
        elif friction != "nominal":
            raise ValueError(friction)
        self.m = m
        self.d = mujoco.MjData(m)
        self.commands = np.zeros(3, dtype=np.float32)

    # ---- helpers -------------------------------------------------------------------------------
    def _R(self):
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.qpos[3:7])
        return R.reshape(3, 3)  # body -> world

    def _refresh(self):
        d = self.d
        R = self._R()
        self.base_lin_vel = R.T @ d.qvel[0:3]          # world lin vel -> body frame
        self.base_ang_vel = d.qvel[3:6].copy()          # MuJoCo free-joint angular vel is already body frame
        self.projected_gravity = R.T @ np.array([0.0, 0.0, -1.0])
        w, x, y, z = d.qpos[3:7]
        self.roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        sp = 2 * (w * y - z * x)
        self.pitch = math.copysign(math.pi / 2, sp) if abs(sp) >= 1 else math.asin(sp)
        self.dof_pos = d.qpos[self.qadr].copy()
        self.dof_vel = d.qvel[self.vadr].copy()

    def _phase_update(self):
        # go2_env._post_physics_step_callback: phase = (episode_length_buf * dt) % period / period (float32)
        elb = torch.tensor([self.episode_length], dtype=torch.long)
        self.phase = ((elb * self.dt) % self.period / self.period)  # float32 tensor (1,)
        self.leg_phase = (self.phase.unsqueeze(1) + torch.from_numpy(FOOT_PHASE_OFFSET).unsqueeze(0)) % 1.0

    def _stance_weight(self):
        phase = self.leg_phase  # canonical order already
        thr, window = self.threshold, self.window
        if window <= 0.0:
            return (phase < thr).float()
        window = min(float(window), 0.25)
        half = 0.5 * window
        sw = (phase < thr).float()
        down = (phase >= thr - half) & (phase <= thr + half)
        sw = torch.where(down, (thr + half - phase) / window, sw)
        wrap_start = 1.0 - window
        up = phase >= wrap_start
        sw = torch.where(up, (phase - wrap_start) / window, sw)
        return torch.clamp(sw, 0.0, 1.0)

    def _obs(self, leg_mask):
        sin_p = torch.sin(2 * np.pi * self.phase).unsqueeze(1)
        cos_p = torch.cos(2 * np.pi * self.phase).unsqueeze(1)
        f = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32)).unsqueeze(0)
        obs = torch.cat((
            f(self.base_lin_vel * self.s_lin),
            f(self.base_ang_vel * self.s_ang),
            f(self.projected_gravity),
            f(self.commands * self.commands_scale),
            f((self.dof_pos - self.default) * self.s_dpos),
            f(self.dof_vel * self.s_dvel),
            self.actions.clone(),
            leg_mask.float(),
            sin_p, cos_p), dim=-1)
        return torch.clip(obs, -self.clip_obs, self.clip_obs)

    def compute_observations(self):
        is_stance = self.leg_phase < self.threshold
        self.obs_swing = self._obs(~is_stance)
        self.obs_stance = self._obs(is_stance)

    def _contact_flags(self):
        d, m = self.d, self.m
        trunk = head = False
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            gs = (c.geom1, c.geom2)
            is_trunk = self.base_trunk_geom[0] in gs
            is_head = any(g in gs for g in self.base_head_geoms)
            if is_trunk or is_head:
                mujoco.mj_contactForce(m, d, i, f6)
                if np.linalg.norm(f6[:3]) > 1.0:
                    trunk |= is_trunk
                    head |= is_head
        return trunk, head

    # ---- reset / step mirroring LeggedRobot ------------------------------------------------------
    def reset(self, rng):
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[0:3] = self.init_pos
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]  # Isaac rot [0,0,0,1] (xyzw) == identity
        d.qpos[self.qadr] = self.default * rng.uniform(0.5, 1.5, 12)  # _reset_dofs
        d.qvel[:] = 0.0
        v = rng.uniform(-0.5, 0.5, 6)  # _reset_root_states: world-frame lin & ang vel
        d.qvel[0:3] = v[0:3]
        d.qvel[3:6] = v[3:6]  # identity orientation -> world == body frame
        mujoco.mj_forward(self.m, d)
        self.actions = torch.zeros(1, 12)
        self.episode_length = 0
        self.phase = torch.zeros(1)
        self.leg_phase = (self.phase.unsqueeze(1) + torch.from_numpy(FOOT_PHASE_OFFSET).unsqueeze(0)) % 1.0
        # BaseTask.reset(): reset_idx(all) then step(zeros) (non-dict -> swing = stance = zeros)
        return self.step(torch.zeros(1, 12), torch.zeros(1, 12))

    def step(self, swing, stance):
        ca = self.clip_actions
        swing = torch.clip(swing, -ca, ca)
        stance = torch.clip(stance, -ca, ca)
        sw = self._stance_weight()[:, DOF_LEG_IDS]  # route_actions_by_leg
        routed = sw * stance + (1.0 - sw) * swing
        self.actions = torch.clip(routed, -ca, ca)
        a = self.actions[0].double().numpy()
        d = self.d
        for _ in range(self.decimation):
            q = d.qpos[self.qadr]
            qd = d.qvel[self.vadr]
            tau = self.kp * (a * self.action_scale + self.default - q) - self.kd * qd
            tau = np.clip(tau, -self.torque_limits, self.torque_limits)
            d.ctrl[self.act_idx] = tau
            mujoco.mj_step(self.m, d)
        # post_physics_step
        self.episode_length += 1
        self._refresh()
        self._phase_update()
        trunk, head = self._contact_flags()
        orient = abs(self.pitch) > 1.0 or abs(self.roll) > 0.8
        finite = bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
        self.compute_observations()
        return dict(trunk_contact=trunk, head_contact=head, orient_fail=orient, finite=finite,
                    fall=bool(trunk or orient or not finite))


# ------------------------------------------------------------------------------------------------
def command_at(schedule, step, dt):
    t = step * dt
    cur = schedule[0][1]
    for t0, cmd in schedule:
        if t + 1e-9 >= t0:
            cur = cmd
    return cur


def run_episode(policy, env, ep_seed, schedule, n_steps, warmup_steps, trace=None):
    rng = np.random.default_rng(ep_seed)
    env.commands[:] = schedule[0][1]
    info = env.reset(rng)
    assert not info["fall"], "fell during reset step"
    obs_sw, obs_st = env.obs_swing, env.obs_stance
    err_sum = yaw_sum = vx_sum = 0.0
    n_err = 0
    fall_step = None
    fall_cause = ""
    head_steps = 0
    for k in range(n_steps):
        new_cmd = command_at(schedule, k, env.dt)
        if np.any(np.abs(np.asarray(new_cmd, dtype=np.float32) - env.commands) > 1e-7):
            # unified_eval assigns the new command then calls get_obs(), which returns the existing
            # obs buffer (old command) -- mirrored: the policy sees the new command from the next step.
            env.commands[:] = new_cmd
        a_sw, a_st = policy.act(obs_sw, obs_st)
        info = env.step(a_sw, a_st)
        obs_sw, obs_st = env.obs_swing, env.obs_stance
        head_steps += int(info["head_contact"])
        if info["fall"]:
            fall_step = k + 1
            fall_cause = "nonfinite" if not info["finite"] else ("trunk_contact" if info["trunk_contact"] else "orientation")
            break
        err = float(np.linalg.norm(env.commands[:2] - env.base_lin_vel[:2]))
        if trace is not None and k % 10 == 0:
            trace.append(dict(step=k + 1, t=(k + 1) * env.dt, cmd_vx=float(env.commands[0]),
                              vx=float(env.base_lin_vel[0]), vy=float(env.base_lin_vel[1]),
                              wz=float(env.base_ang_vel[2]), z=float(env.d.qpos[2]),
                              roll=env.roll, pitch=env.pitch, err=err))
        if k + 1 > warmup_steps:
            err_sum += err
            yaw_sum += abs(float(env.commands[2] - env.base_ang_vel[2]))
            vx_sum += float(env.base_lin_vel[0])
            n_err += 1
    return dict(fall=int(fall_step is not None), fall_step=fall_step if fall_step else "",
                fall_time_s=(fall_step * env.dt) if fall_step else "", fall_cause=fall_cause,
                steps_completed=fall_step if fall_step else n_steps,
                tracking_error=err_sum / n_err if n_err else float("nan"),
                yaw_error=yaw_sum / n_err if n_err else float("nan"),
                mean_vx=vx_sum / n_err if n_err else float("nan"),
                tracked_steps=n_err, head_contact_steps=head_steps,
                final_x=float(env.d.qpos[0]), final_y=float(env.d.qpos[1]))


SCHEDULE = [(0.0, (0.5, 0.0, 0.0)), (5.0, (0.3, 0.0, 0.0)), (10.0, (0.6, 0.0, 0.0)), (15.0, (0.45, 0.0, 0.0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--group", required=True)
    ap.add_argument("--friction", choices=("nominal", "low"), required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--episode-seed-base", type=int, default=5000)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--warmup-seconds", type=float, default=1.0)
    ap.add_argument("--fidelity-vx", type=float, default=None, help="constant (vx,0,0) command instead of schedule")
    ap.add_argument("--sim-dt", type=float, default=None)
    ap.add_argument("--decimation", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace-out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    pol = Policy(args.run_dir)
    env = Go2MuJoCo(pol.cfg["environment"], args.friction, args.sim_dt, args.decimation)
    sched = [(0.0, (args.fidelity_vx, 0.0, 0.0))] if args.fidelity_vx is not None else SCHEDULE
    n_steps = int(round(args.seconds / env.dt))
    warm = int(round(args.warmup_seconds / env.dt))
    rows, traces = [], []
    t0 = time.time()
    for e in range(args.episodes):
        tr = [] if args.trace_out else None
        r = run_episode(pol, env, args.episode_seed_base + e, sched, n_steps, warm, tr)
        r.update(group=args.group, method=pol.method, training_seed=pol.cfg["seed"], friction=args.friction,
                 episode=e, episode_seed=args.episode_seed_base + e, sim_dt=env.sim_dt, decimation=env.decimation,
                 checkpoint_sha256=pol.ckpt_sha)
        rows.append(r)
        if tr is not None:
            for x in tr:
                x.update(episode=e)
            traces.extend(tr)
        print(json.dumps({k: r[k] for k in ("group", "training_seed", "friction", "episode", "fall", "fall_time_s",
                                            "fall_cause", "tracking_error", "mean_vx")}), flush=True)
    keys = ["group", "method", "training_seed", "friction", "episode", "episode_seed", "fall", "fall_step",
            "fall_time_s", "fall_cause", "steps_completed", "tracking_error", "yaw_error", "mean_vx", "tracked_steps",
            "head_contact_steps", "final_x", "final_y", "sim_dt", "decimation", "checkpoint_sha256"]
    tmp = args.out + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, args.out)
    if args.trace_out:
        with open(args.trace_out, "w", newline="") as f:
            w = csv.DictWriter(f, list(traces[0].keys()))
            w.writeheader()
            w.writerows(traces)
    print("done %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
