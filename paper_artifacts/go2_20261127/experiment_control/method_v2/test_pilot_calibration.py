"""Resource calibration can open the queue before the pilot finishes training."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import supervisor as s


class PilotCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="method_v2_pilot_test_")
        self.control = Path(self.temporary.name)
        self.run = self.control / "pilot_run"
        self.run.mkdir()
        self.started = 1000.0
        self.job = dict(order=1, variant="P0_default", method="proposed_zero_sum", seed=101,
                        run_dir=str(self.run), physical_run_dir=str(self.run), status="running",
                        pid=123, gpu="1", peak_memory_mib=0, iteration=0,
                        started_epoch=self.started, paused_seconds=0, attempt=1, failures=[])
        self.state = dict(pilot=dict(calibrated=False, order=1, started_epoch=self.started,
                                    samples=0, peak_memory_mib=0),
                          peak_memory_mib=0, jobs=[self.job])
        self.patches = [patch.object(s, "CONTROL", self.control), patch.object(s, "STAGE", 1),
                        patch.object(s, "event"), patch.object(s, "deviation")]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def sample(self, iteration=100, elapsed=180, memory=4182, repeats=1):
        (self.run / "progress.json").write_text(json.dumps(dict(iteration=iteration)))
        with patch.object(s.time, "time", return_value=self.started + elapsed):
            for unused in range(repeats):
                s.sample(self.job, self.state, {self.job["pid"]: memory})

    def test_time_iteration_samples_and_memory_are_all_required(self):
        self.sample(iteration=99, elapsed=180, repeats=3)
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.sample(iteration=100, elapsed=179)
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.sample(iteration=100, elapsed=180)
        self.assertTrue(self.state["pilot"]["calibrated"])

    def test_single_sample_does_not_open_queue(self):
        self.sample(iteration=2775, elapsed=4400)
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.sample(iteration=2775, elapsed=4400)
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.sample(iteration=2775, elapsed=4400)
        self.assertTrue(self.state["pilot"]["calibrated"])

    def test_no_gpu_memory_measurement_does_not_open_queue(self):
        self.sample(iteration=2775, elapsed=4400, memory=0, repeats=5)
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.assertFalse((self.control / "pilot_resource_measurement.json").exists())

    def test_resource_estimate_is_not_claimed_as_full_measurement(self):
        self.sample(iteration=100, elapsed=180, repeats=3)
        pilot = self.state["pilot"]
        self.assertEqual(pilot["calibration_kind"], "resource_sample")
        self.assertFalse(pilot.get("full_run_measured", False))
        self.assertNotIn("measured_run_seconds", pilot)
        self.assertGreater(pilot["estimated_run_seconds"], 0)
        self.assertTrue((self.control / "pilot_resource_measurement.json").exists())
        self.assertFalse((self.control / "pilot_measurement.json").exists())

    def test_completion_records_real_duration_after_early_calibration(self):
        self.sample(iteration=100, elapsed=180, repeats=3)
        self.job["paused_seconds"] = 30
        with patch.object(s, "completion", return_value=True), \
             patch.object(s.time, "time", return_value=self.started + 4800):
            s.finish(self.job, self.state, 0)
        pilot = self.state["pilot"]
        self.assertTrue(pilot["calibrated"])
        self.assertTrue(pilot["full_run_measured"])
        self.assertEqual(pilot["calibration_kind"], "complete_run")
        self.assertEqual(pilot["measured_iterations"], 3000)
        self.assertEqual(pilot["measured_run_seconds"], 4770)
        self.assertEqual(self.job["status"], "completed")
        saved = json.loads((self.control / "pilot_measurement.json").read_text())
        self.assertEqual(saved["measured_run_seconds"], 4770)

    def test_other_job_sampling_cannot_replace_pilot(self):
        self.sample(iteration=100, elapsed=180, repeats=3)
        before = copy.deepcopy(self.state["pilot"])
        other = dict(self.job, order=2, variant="V1_wide", pid=456, gpu="4")
        with patch.object(s.time, "time", return_value=self.started + 1000):
            s.sample(other, self.state, {456: 5000})
        self.assertEqual(self.state["pilot"], before)

    def test_eta_available_before_first_completed_run(self):
        self.sample(iteration=100, elapsed=180, repeats=3)
        self.state["jobs"].append(dict(status="pending", variant="V1_wide", seed=101))
        s.estimate(self.state)
        self.assertGreater(self.state["eta"]["remaining_gpu_seconds"], 0)
        self.assertGreater(self.state["eta"]["optimistic_remaining_seconds"], 0)
        self.assertNotIn("measured_run_seconds", self.state["pilot"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
