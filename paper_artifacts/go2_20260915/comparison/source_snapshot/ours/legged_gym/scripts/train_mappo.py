import isaacgym  # noqa: F401

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def train(args):
    # Keep the command short for Go2 users while preserving explicit task names.
    if args.task == "go2":
        args.task = "go2_mappo"
    env, _ = task_registry.make_env(name=args.task, args=args)
    mappo_runner, train_cfg = task_registry.make_mappo_alg_runner(
        env=env,
        name=args.task,
        args=args,
    )
    remaining_iterations = max(
        int(train_cfg.runner.max_iterations)
        - int(mappo_runner.current_learning_iteration),
        0,
    )
    if remaining_iterations == 0:
        print(
            "Training target already reached: "
            f"iteration={mappo_runner.current_learning_iteration}, "
            f"target={train_cfg.runner.max_iterations}"
        )
        mappo_runner.record_already_complete()
        return
    mappo_runner.learn(
        num_learning_iterations=remaining_iterations,
        init_at_random_ep_len=True,
    )


if __name__ == "__main__":
    args = get_args()
    train(args)
