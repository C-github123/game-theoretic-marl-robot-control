from legged_gym import LEGGED_GYM_ROOT_DIR, LEGGED_GYM_ENVS_DIR

from legged_gym.envs.go2.go2_config import GO2RoughCfg, GO2RoughCfgPPO
from legged_gym.envs.go2.go2_env import GO2Robot
from legged_gym.envs.go2.go2_config_mappo import GO2RoughCfgMAPPO, GO2RoughCfgMAPPOPPO
from legged_gym.envs.go2.go2_env_mappo import GO2RobotMAPPO
from .base.legged_robot import LeggedRobot

from legged_gym.utils.task_registry import task_registry

task_registry.register( "go2", GO2Robot, GO2RoughCfg(), GO2RoughCfgPPO())
task_registry.register( "go2_mappo", GO2RobotMAPPO, GO2RoughCfgMAPPO(), GO2RoughCfgMAPPOPPO())
