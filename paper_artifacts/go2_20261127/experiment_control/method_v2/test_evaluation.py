"""CPU-only checks for selection boundaries, exact push reuse, and statistics."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import analyze
import evaluate


def rows():
    result = []
    for variant in analyze.VARIANTS:
        for seed in range(101, 105):
            for condition in evaluate.CONDITIONS:
                result.append(dict(variant=variant, seed=seed, condition=condition, falls_per_100_episodes=10.,
                    fall_event_count=10, episode_count=100, velocity_tracking_error=1.))
    return result


class EvaluationTests(unittest.TestCase):
    def test_selection_no_improvement_and_boundary(self):
        data = rows()
        self.assertIsNone(analyze.stage1_selection(data)["selected_variant"])
        for row in data:
            if row["variant"] == "V1_wide":
                row["falls_per_100_episodes"] = 9.
                row["velocity_tracking_error"] = 1.15
        self.assertEqual(analyze.stage1_selection(data)["selected_variant"], "V1_wide")
        for row in data:
            if row["variant"] == "V1_wide":
                row["velocity_tracking_error"] = 1.15000001
        self.assertIsNone(analyze.stage1_selection(data)["selected_variant"])

    def test_selection_tie_order(self):
        data = rows()
        for row in data:
            if row["variant"] in ("V1_wide", "V2_wide_angvel"):
                row["falls_per_100_episodes"] = 9.
        self.assertEqual(analyze.stage1_selection(data)["selected_variant"], "V1_wide")

    def test_original_push_function_cpu(self):
        env = SimpleNamespace(dt=.02, num_envs=4, device="cpu", root_states=torch.zeros((4, 13)), sim=None)
        env.gym = SimpleNamespace(set_actor_root_state_tensor_indexed=lambda *args: None,
                                  refresh_actor_root_state_tensor=lambda *args: None)
        samples = []
        namespace = dict(env=env, torch=torch, math=math, v2=None,
            gymtorch=SimpleNamespace(unwrap_tensor=lambda value: value), args=SimpleNamespace(condition="push_x1.5"),
            protocol=json.loads((evaluate.SUPPLEMENT / "protocol.json").read_text()), push_samples=samples)
        exec(compile(evaluate.push_function(), "original_push", "exec"), namespace)
        function = namespace["inject_push"]
        self.assertFalse(function(0))
        self.assertFalse(function(99))
        for step in (100, 200, 700, 1400):
            self.assertTrue(function(step))
            direction = -1 if step // 100 % 2 else 1
            self.assertTrue(torch.allclose(env.root_states[:, 7], torch.full((4,), 1.8 * direction)))
            self.assertTrue(torch.allclose(env.root_states[:, 8], torch.full((4,), -.9 * direction)))
        self.assertEqual([item["step"] for item in samples], [100, 200, 700, 1400])

    def test_source_and_adaptation(self):
        manifest = evaluate.verify_source()
        self.assertEqual(len(manifest["code_hash"]), 64)
        source, diff = evaluate.adapted_source()
        compile(source, "adapted_evaluator", "exec")
        self.assertIn("install_method_push(env, v2, output)", diff)
        self.assertIn('"eval_method_v2" / METHOD_CONDITION', source)

    def test_registered_statistics(self):
        methods = analyze.statistical_methods()
        result = methods.permutation_test([0., 0.], [0., 0.], permutations=100, seed=analyze.RNG_SEED)
        self.assertEqual(result["p"], 1.)
        result = methods.effect_estimates([1., 1.], [2., 2.])
        self.assertEqual(result["welch_ci95"], [-1., -1.])
        self.assertIsNone(result["hedges_g"])
        self.assertEqual(methods.holm_two([.01, .04]), [.02, .04])

    def test_raw_table_columns(self):
        data = rows()
        for row in data:
            row["falls_per_100_episodes"] = dict(low_friction=1., nominal=3., **{"push_x1.5": 2.})[row["condition"]]
        text = "\n".join(analyze.raw_table(data))
        self.assertIn("| 10 / 100 | 1 | 10 / 100 | 2 | 3 | 10 / 100 | 3 | 1 |", text)

    def test_stage2_report_and_sample_sizes(self):
        data = []
        for variant in ("V1_wide", "C0_cooperative", "P0_default"):
            for seed in range(201, 213 if variant == "P0_default" else 221):
                for condition in evaluate.CONDITIONS:
                    data.append(dict(variant=variant, seed=seed, condition=condition,
                        falls_per_100_episodes=float(seed % 5), fall_event_count=seed % 5,
                        episode_count=100, velocity_tracking_error=.1))
        methods = analyze.statistical_methods()
        original = methods.permutation_test
        methods.permutation_test = lambda a, b, **kwargs: original(a, b, permutations=100, seed=analyze.RNG_SEED)
        with patch.object(analyze, "read", return_value={"selected_variant": "V1_wide"}), \
             patch.object(analyze, "sha", return_value="test"), \
             patch.object(analyze, "statistical_methods", return_value=methods):
            lines, result = analyze.analyze_stage2(data)
        self.assertEqual(result["hypotheses"][2]["n_comparator"], 12)
        self.assertEqual(result["hypotheses"][2]["n_proposed"], 20)
        self.assertIn("| 20 / 12 |", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
