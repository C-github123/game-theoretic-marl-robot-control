"""Deterministic, read-only observation of the frozen reward allocation call."""
import json
import math
from pathlib import Path

import numpy as np


SAMPLE_EVERY_STEPS = 100
REFERENCE_ADV_Q_SCALE = 0.0015
QUANTILES = {"p01": 0.01, "p05": 0.05, "p50": 0.5, "p95": 0.95, "p99": 0.99}


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cpu_array(value):
    # detach/cpu/numpy never writes back to the simulator tensor.
    return value.detach().cpu().numpy().astype(np.float64, copy=True).reshape(-1)


class Distribution:
    def __init__(self, edges):
        self.edges = edges
        self.histogram = np.zeros(len(edges) - 1, dtype=np.int64)
        self.count = 0
        self.total = self.square_total = self.absolute_total = 0.0
        self.minimum = self.maximum = None
        self.samples = []

    def add(self, values):
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite reward in q observer")
        self.count += values.size
        self.total += float(values.sum())
        self.square_total += float(np.square(values).sum())
        self.absolute_total += float(np.abs(values).sum())
        self.minimum = float(values.min()) if self.minimum is None else min(self.minimum, float(values.min()))
        self.maximum = float(values.max()) if self.maximum is None else max(self.maximum, float(values.max()))
        self.histogram += np.histogram(values, self.edges)[0]
        self.samples.append(values.astype(np.float32))

    def summary(self, exact=False):
        if not self.count:
            return {"count": 0, "mean": None, "sd": None, "min": None, "max": None,
                    "mean_abs": None, "quantiles": None}
        mean = self.total / self.count
        variance = max(0.0, (self.square_total - self.total * mean) / max(1, self.count - 1))
        values = np.concatenate(self.samples) if exact else None
        return dict(count=self.count, mean=mean, sd=math.sqrt(variance),
                    min=self.minimum, max=self.maximum, mean_abs=self.absolute_total / self.count,
                    quantiles={name: float(np.quantile(values, q)) for name, q in QUANTILES.items()}
                    if exact else None)


class Observer:
    def __init__(self, env, run):
        self.env = env
        self.run = Path(run)
        self.cfg = env.cfg.rewards_mappo
        self.configured_scale = float(self.cfg.adv_q_scale)
        self.q_clip = float(self.cfg.q_clip)
        bound = self.q_clip if self.q_clip > 0 else 0.03
        self.edges = np.concatenate(([-np.inf], np.linspace(-bound - 1e-7, bound + 1e-7, 601), [np.inf]))
        self.distributions = {name: Distribution(self.edges) for name in
                              ("q_t", "raw_q", "stance_q_contribution", "swing_q_contribution")}
        self.full_distributions = {name: Distribution(self.edges) for name in ("q_t", "raw_q")}
        self.steps = self.sampled_steps = self.clip_count = self.strict_clip_count = 0
        self.full_count = self.full_clip_count = 0
        self.reference_clipped_abs_total = 0.0
        self.reference_clipped_count = 0
        self.observed_scale_ratios = []
        self.schedule_scales = set()
        self.maximum_scale_schedule_error = 0.0
        self.last_scale = None
        self.closed = False
        self.log = (self.run / "q_distribution.jsonl").open("x", buffering=1)
        self.original_metrics = env._set_reward_allocation_step_metrics
        self.original_schedule = env._zero_sum_schedule_scale

        def schedule(*args, **kwargs):
            value = self.original_schedule(*args, **kwargs)
            self.last_scale = float(value)
            return value

        def metrics(raw_q, clipped_q, q_clip_fraction, stance_q_contribution,
                    swing_q_contribution, allocated_q_sum):
            result = self.original_metrics(raw_q, clipped_q, q_clip_fraction,
                                           stance_q_contribution, swing_q_contribution, allocated_q_sum)
            self.steps += 1
            if self.steps % SAMPLE_EVERY_STEPS == 0:
                self.observe(raw_q, clipped_q, q_clip_fraction, stance_q_contribution,
                             swing_q_contribution)
            return result

        self.schedule_hook = schedule
        self.metrics_hook = metrics
        env._zero_sum_schedule_scale = schedule
        env._set_reward_allocation_step_metrics = metrics

    def schedule_alpha(self, iteration):
        warmup = int(getattr(self.cfg, "zero_sum_warmup_iter", 0))
        ramp_end = int(getattr(self.cfg, "zero_sum_ramp_end_iter", warmup))
        if iteration is None:
            return 1.0
        if iteration < warmup:
            return 0.0
        if ramp_end > warmup and iteration < ramp_end:
            return float(iteration - warmup) / (ramp_end - warmup)
        return 1.0

    def observe(self, raw_q, clipped_q, flags, stance_q, swing_q):
        values = dict(raw_q=cpu_array(raw_q), q_t=cpu_array(clipped_q),
                      stance_q_contribution=cpu_array(stance_q), swing_q_contribution=cpu_array(swing_q))
        clip_flags = cpu_array(flags)
        count = values["q_t"].size
        assert all(value.size == count for value in values.values()) and clip_flags.size == count
        self.sampled_steps += 1
        clip_count = int(clip_flags.sum())
        strict_clip_count = int((np.abs(values["raw_q"]) > self.q_clip).sum()) if self.q_clip > 0 else 0
        self.clip_count += clip_count
        self.strict_clip_count += strict_clip_count
        iteration = getattr(self.env, "current_learning_iteration", None)
        alpha = self.schedule_alpha(iteration)
        scale = self.last_scale
        enabled = bool(getattr(self.cfg, "enable_zero_sum_reward", True)) and bool(self.cfg.enable_q_reward)
        if enabled:
            assert scale is not None, "Frozen reward did not call the observed schedule"
            self.schedule_scales.add(scale)
            error = abs(scale - self.configured_scale * alpha)
            self.maximum_scale_schedule_error = max(self.maximum_scale_schedule_error, error)
            if alpha > 0:
                self.observed_scale_ratios.append(scale / (REFERENCE_ADV_Q_SCALE * alpha))
                if self.configured_scale != 0:
                    reference = values["raw_q"] * (REFERENCE_ADV_Q_SCALE / self.configured_scale)
                    if self.q_clip > 0:
                        reference = np.clip(reference, -self.q_clip, self.q_clip)
                    self.reference_clipped_abs_total += float(np.abs(reference).sum())
                    self.reference_clipped_count += count
        for name, value in values.items():
            self.distributions[name].add(value)
        if alpha == 1 and enabled:
            self.full_count += count
            self.full_clip_count += clip_count
            for name in self.full_distributions:
                self.full_distributions[name].add(values[name])
        row = dict(environment_step=self.steps, training_iteration_zero_based=iteration,
                   count=count, actual_schedule_scale=scale, schedule_alpha=alpha,
                   clip_fraction=clip_count / count, strict_clip_fraction=strict_clip_count / count)
        for name, value in values.items():
            distribution = Distribution(self.edges)
            distribution.add(value)
            row[name] = distribution.summary(exact=True)
        self.log.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        if self.sampled_steps % 25 == 0:
            self.flush()

    def summary(self, exact=False):
        count = self.distributions["q_t"].count
        result = dict(schema_version=1, sample_every_steps=SAMPLE_EVERY_STEPS,
                      sampling="Every 100th reward-metrics call after install; every environment; no RNG",
                      sampled_steps=self.sampled_steps, observed_environment_steps=self.steps, count=count,
                      exact_quantiles=exact, quantiles_storage_dtype="float32 (original reward precision)",
                      clip_fraction=self.clip_count / count if count else None,
                      strict_clip_fraction=self.strict_clip_count / count if count else None,
                      clip_definition="Frozen flag: abs(raw_q) >= q_clip - 1e-6; strict uses > q_clip",
                      schedule_scales=sorted(self.schedule_scales),
                      q_clip=self.q_clip, closed=self.closed,
                      full_schedule=dict(count=self.full_count,
                          clip_fraction=self.full_clip_count / self.full_count if self.full_count else None,
                          **{name: value.summary(exact) for name, value in self.full_distributions.items()}),
                      **{name: value.summary(exact) for name, value in self.distributions.items()})
        result["scaling_check"] = dict(
            configured_adv_q_scale=self.configured_scale, reference_adv_q_scale=REFERENCE_ADV_Q_SCALE,
            expected_preclip_ratio=self.configured_scale / REFERENCE_ADV_Q_SCALE,
            observed_scale_over_reference_alpha_min=min(self.observed_scale_ratios) if self.observed_scale_ratios else None,
            observed_scale_over_reference_alpha_max=max(self.observed_scale_ratios) if self.observed_scale_ratios else None,
            maximum_scale_schedule_error=self.maximum_scale_schedule_error,
            same_trajectory_reference_clipped_mean_abs=self.reference_clipped_abs_total / self.reference_clipped_count
            if self.reference_clipped_count else None,
            same_trajectory_reference_count=self.reference_clipped_count,
            interpretation="Same sampled trajectories and score normalizers, varying scale only; not a comparison of separately trained policies")
        result["q_t_histogram"] = dict(
            edges=[None if not np.isfinite(x) else float(x) for x in self.edges],
            first_edge="-infinity", last_edge="+infinity",
            counts=self.distributions["q_t"].histogram.tolist())
        return result

    def flush(self):
        self.log.flush()
        atomic(self.run / "q_distribution_summary.json", self.summary(exact=False))

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.log.close()
        atomic(self.run / "q_distribution_summary.json", self.summary(exact=True))
        if self.env._set_reward_allocation_step_metrics is self.metrics_hook:
            self.env._set_reward_allocation_step_metrics = self.original_metrics
        if self.env._zero_sum_schedule_scale is self.schedule_hook:
            self.env._zero_sum_schedule_scale = self.original_schedule


def install(env, run):
    return Observer(env, run)
