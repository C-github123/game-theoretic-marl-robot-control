from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.envs.go2.go2_env import GO2Robot
from legged_gym.envs.go2.go2_config_mappo import GO2RoughCfgMAPPO, GO2RoughCfgMAPPOPPO
from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
from legged_gym.envs.go2.go2_config_masq import GO2RoughCfgMASQ, GO2RoughCfgMASQPPO
from legged_gym.envs.go2.go2_env_masq import GO2RobotMASQ
from legged_gym.envs.go2.go2_config_sim2real_safe import (
    GO2RoughCfgSim2RealSafe,
    GO2RoughCfgSim2RealSafePPO,
)
from legged_gym.envs.go2.go2_env_sim2real_safe import GO2RobotSim2RealSafe
from legged_gym.envs.go2.go2_config_sim2real_safe_b2 import (
    GO2RoughCfgSim2RealSafeB2,
    GO2RoughCfgSim2RealSafeB2PPO,
)
from legged_gym.envs.go2.go2_config_sim2real_dynamics_robust import (
    GO2RoughCfgDynamicsRobustD1,
    GO2RoughCfgDynamicsRobustD2,
    GO2RoughCfgDynamicsRobustD3,
    GO2RoughCfgDynamicsRobustPPO,
)
from legged_gym.envs.go2.go2_env_sim2real_dynamics_robust import (
    GO2RobotSim2RealDynamicsRobust,
)
from legged_gym.envs.go2.go2_config_sim2real_system_id import (
    GO2RoughCfgSim2RealSystemID,
    GO2RoughCfgSim2RealSystemIDPPO,
)
from legged_gym.envs.go2.go2_env_sim2real_system_id import (
    GO2RobotSim2RealSystemID,
)
from .base.legged_robot import LeggedRobot

from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2", GO2Robot, GO2RoughCfg(), GO2RoughCfgPPO())
task_registry.register( "go2_mappo", GO2RobotMAPPO, GO2RoughCfgMAPPO(), GO2RoughCfgMAPPOPPO())
task_registry.register( "go2_masq", GO2RobotMASQ, GO2RoughCfgMASQ(), GO2RoughCfgMASQPPO())
task_registry.register(
    "go2_mappo_sim2real_safe",
    GO2RobotSim2RealSafe,
    GO2RoughCfgSim2RealSafe(),
    GO2RoughCfgSim2RealSafePPO(),
)
task_registry.register(
    "go2_mappo_sim2real_safe_b2",
    GO2RobotSim2RealSafe,
    GO2RoughCfgSim2RealSafeB2(),
    GO2RoughCfgSim2RealSafeB2PPO(),
)
task_registry.register(
    "go2_mappo_sim2real_dynamics_robust_d1",
    GO2RobotSim2RealDynamicsRobust,
    GO2RoughCfgDynamicsRobustD1(),
    GO2RoughCfgDynamicsRobustPPO(),
)
task_registry.register(
    "go2_mappo_sim2real_dynamics_robust_d2",
    GO2RobotSim2RealDynamicsRobust,
    GO2RoughCfgDynamicsRobustD2(),
    GO2RoughCfgDynamicsRobustPPO(),
)
task_registry.register(
    "go2_mappo_sim2real_dynamics_robust_d3",
    GO2RobotSim2RealDynamicsRobust,
    GO2RoughCfgDynamicsRobustD3(),
    GO2RoughCfgDynamicsRobustPPO(),
)
task_registry.register(
    "go2_mappo_sim2real_system_id",
    GO2RobotSim2RealSystemID,
    GO2RoughCfgSim2RealSystemID(),
    GO2RoughCfgSim2RealSystemIDPPO(),
)
