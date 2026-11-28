import json, sys
import torch, mujoco
MV2 = "/data/xiuze_xia/jingwen/method_v2_runs"
PPO = "/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/single_agent_ppo"
runs = {"V3": f"{MV2}/V3_wide_angvel_kappa/seed_201", "C0": f"{MV2}/C0_cooperative/seed_201",
        "P0": f"{MV2}/P0_default/seed_201", "PPO": f"{PPO}/seed_1"}
base = None
for g, r in runs.items():
    st = torch.load(r + "/model_3000.pt", map_location="cpu", weights_only=False)
    cfg = json.load(open(r + "/unified_config.json"))
    print(g, cfg["method"], cfg["seed"], "keys:", [k for k in st.keys()])
    print("  model keys:", [(k, tuple(v.shape)) for k, v in st["model_state_dict"].items() if "actor" in k or "std" in k][:20])
    print("  policy cfg:", cfg["training"]["policy"])
    env = cfg["environment"]
    if base is None:
        base = env
    else:
        def diff(a, b, p=""):
            if isinstance(a, dict) and isinstance(b, dict):
                for k in set(a) | set(b):
                    diff(a.get(k), b.get(k), p + "/" + k)
            elif a != b:
                print("   DIFF", p, a, "->", b)
        diff(base, env)
m = mujoco.MjModel.from_xml_path("/data/xiuze_xia/jingwen/unitree_mujoco/unitree_robots/go2/scene.xml")
print("opt dt", m.opt.timestep, "cone", m.opt.cone, "impratio", m.opt.impratio)
print("joints", [m.joint(i).name for i in range(m.njnt)], "qposadr", list(m.jnt_qposadr))
print("actuators", [(m.actuator(i).name, m.joint(m.actuator_trnid[i, 0]).name, list(m.actuator_ctrlrange[i])) for i in range(m.nu)])
for i in range(m.ngeom):
    g = m.geom(i)
    if m.geom_contype[i] or m.geom_conaffinity[i]:
        print("geom", i, g.name, "body", m.body(m.geom_bodyid[i]).name, "type", m.geom_type[i], "fric", list(m.geom_friction[i]), "prio", m.geom_priority[i], "condim", m.geom_condim[i])
print("dof damping", list(m.dof_damping), "armature", list(m.dof_armature), "frictionloss", list(m.dof_frictionloss))
print("total mass", sum(m.body_mass))
