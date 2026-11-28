"""CPU checks for observational purity and scale/clip accounting."""
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from q_observer import install


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Environment:
    def __init__(self, scale=0.006, cooperative=False):
        self.cfg = SimpleNamespace(rewards_mappo=SimpleNamespace(
            adv_q_scale=scale, q_clip=0.03, zero_sum_warmup_iter=80,
            zero_sum_ramp_end_iter=140, enable_zero_sum_reward=True, enable_q_reward=True))
        self.current_learning_iteration = 200
        self.cooperative = cooperative
        self.calls = 0

    def _zero_sum_schedule_scale(self):
        iteration = self.current_learning_iteration
        alpha = 0 if iteration < 80 else (iteration - 80) / 60 if iteration < 140 else 1
        return self.cfg.rewards_mappo.adv_q_scale * alpha

    def _set_reward_allocation_step_metrics(self, *values):
        self.calls += 1
        self.last_values = values
        return "preserved return"

    def reward(self):
        raw = np.asarray([-0.06, -0.012, 0.006, 0.048], dtype=np.float32)
        raw *= self._zero_sum_schedule_scale() / 0.006
        clipped = np.clip(raw, -0.03, 0.03)
        flags = np.abs(raw) >= 0.03 - 1e-6
        stance = np.zeros_like(raw) if self.cooperative else clipped
        swing = -stance
        tensors = tuple(Tensor(value) for value in (raw, clipped, flags, stance, swing, stance + swing))
        before = [tensor.values.copy() for tensor in tensors]
        result = self._set_reward_allocation_step_metrics(*tensors)
        for tensor, old in zip(tensors, before):
            np.testing.assert_array_equal(tensor.values, old)
        return result


class ObserverTests(unittest.TestCase):
    def test_preserves_rewards_rng_and_returns_and_verifies_fourfold_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Environment()
            original_metrics = env._set_reward_allocation_step_metrics
            original_schedule = env._zero_sum_schedule_scale
            observer = install(env, directory)
            py_rng, np_rng = random.getstate(), np.random.get_state()
            for _ in range(200):
                self.assertEqual(env.reward(), "preserved return")
            self.assertEqual(random.getstate(), py_rng)
            np.testing.assert_equal(np.random.get_state(), np_rng)
            observer.close()
            observer.close()
            self.assertEqual(env.calls, 200)
            self.assertEqual(env._set_reward_allocation_step_metrics, original_metrics)
            self.assertEqual(env._zero_sum_schedule_scale, original_schedule)
            summary = json.loads((Path(directory) / "q_distribution_summary.json").read_text())
            self.assertEqual(summary["sampled_steps"], 2)
            self.assertEqual(summary["count"], 8)
            self.assertEqual(summary["clip_fraction"], 0.5)
            self.assertEqual(summary["strict_clip_fraction"], 0.5)
            self.assertEqual(summary["full_schedule"]["count"], 8)
            self.assertEqual(sum(summary["q_t_histogram"]["counts"]), 8)
            self.assertEqual(summary["scaling_check"]["observed_scale_over_reference_alpha_min"], 4)
            self.assertEqual(summary["scaling_check"]["observed_scale_over_reference_alpha_max"], 4)
            self.assertEqual(summary["scaling_check"]["maximum_scale_schedule_error"], 0)
            self.assertAlmostEqual(summary["scaling_check"]["same_trajectory_reference_clipped_mean_abs"], 0.007875)
            self.assertTrue(summary["exact_quantiles"])
            self.assertTrue(summary["closed"])

    def test_warmup_and_cooperative_applied_q(self):
        with tempfile.TemporaryDirectory() as directory:
            env = Environment(cooperative=True)
            observer = install(env, directory)
            env.current_learning_iteration = 50
            for _ in range(100):
                env.reward()
            env.current_learning_iteration = 110
            for _ in range(100):
                env.reward()
            observer.flush()
            intermediate = json.loads((Path(directory) / "q_distribution_summary.json").read_text())
            self.assertFalse(intermediate["exact_quantiles"])
            self.assertIsNone(intermediate["q_t"]["quantiles"])
            observer.close()
            summary = json.loads((Path(directory) / "q_distribution_summary.json").read_text())
            self.assertEqual(summary["full_schedule"]["count"], 0)
            self.assertEqual(summary["schedule_scales"], [0, 0.003])
            self.assertGreater(summary["q_t"]["mean_abs"], 0)
            self.assertEqual(summary["stance_q_contribution"]["mean_abs"], 0)
            self.assertEqual(summary["swing_q_contribution"]["mean_abs"], 0)
            self.assertEqual(summary["scaling_check"]["observed_scale_over_reference_alpha_min"], 4)


if __name__ == "__main__":
    unittest.main()
