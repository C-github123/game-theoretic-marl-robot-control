import isaacgym  # noqa: F401
import os

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def train(args):
    if args.task == 'go2_masq' and os.environ.get('MASQ_PAPER_ROOT'):
        from scripts.masq_formal_train import train as formal_train
        return formal_train(args)
    # Keep the command short for Go2 users while preserving explicit task names.
    if args.task == "go2":
        args.task = "go2_mappo"
    env, _ = task_registry.make_env(name=args.task, args=args)
    mappo_runner, train_cfg = task_registry.make_mappo_alg_runner(
        env=env,
        name=args.task,
        args=args,
    )
    mappo_runner.learn(
        num_learning_iterations=(max(0, train_cfg.runner.max_iterations - mappo_runner.current_learning_iteration)
                                 if args.task == 'go2_masq' else train_cfg.runner.max_iterations),
        init_at_random_ep_len=True,
    )


if __name__ == "__main__":
    args = get_args()
    train(args)
