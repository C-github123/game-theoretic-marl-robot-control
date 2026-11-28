"""CPU-only checks of resource admission, pilot gating, and failure preservation."""
import json
from pathlib import Path
import signal
import tempfile
import time
import unittest
from unittest.mock import patch

import supervisor as s


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="method_v2_scheduler_test_")
        self.root = Path(self.temporary.name)
        self.control = self.root / "control"
        self.storage = self.root / "storage"
        self.control.mkdir()
        (self.control / "launcher.py").write_text("test fixture\n")
        (self.control / "STAGE1_PLAN.md").write_text("test fixture\n")
        self.run = self.storage / "P0_default/seed_101"
        self.run.parent.mkdir(parents=True)
        self.job = dict(order=1, variant="P0_default", method="proposed_zero_sum", seed=101,
                        run_dir=str(self.run), physical_run_dir=str(self.run), attempt=0,
                        status="pending", failures=[], gpu=None, pid=None)
        self.state = dict(pilot=dict(calibrated=False), peak_memory_mib=0, jobs=[self.job])
        self.patches = [patch.object(s, "CONTROL", self.control), patch.object(s, "STORAGE", self.storage),
                        patch.object(s, "STATE_PATH", self.control / "state.json"),
                        patch.object(s, "validate_registration"), patch.object(s, "event"),
                        patch.object(s, "runtime_environment", return_value={}),
                        patch.object(s, "identity", return_value="test-start")]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def attempt_launch(self, utilization=0, free_mib=30000, disk_free=20*s.GIB, gpu="2"):
        with patch.object(s, "inventory", return_value={gpu: dict(uuid="GPU-test", utilization=utilization,
                                                                free_mib=free_mib, compute_pids=[999])}), \
             patch.object(s, "disks", return_value={"/data": disk_free}), \
             patch.object(s.subprocess, "Popen") as popen:
            popen.return_value.pid = 123456
            result = s.launch(self.job, gpu, self.state, {}, {"files": {}})
            return result, popen.called

    def test_rejects_busy_card_and_exact_memory_boundary(self):
        self.assertEqual(self.attempt_launch(utilization=30), (False, False))
        self.assertEqual(self.attempt_launch(free_mib=20480), (False, False))
        self.assertFalse(self.run.exists())

    def test_rechecks_disk_before_creation(self):
        self.assertEqual(self.attempt_launch(disk_free=10*s.GIB-1), (False, False))
        self.assertFalse(self.run.exists())

    def test_only_gpu_zero_one_two_and_five_authorized(self):
        self.assertEqual(s.GPUS, ("0", "1", "2", "5"))
        for gpu in ("3", "4", "6", "7"):
            with self.assertRaises(AssertionError):
                self.attempt_launch(gpu=gpu)

    def test_admitted_launch_records_provenance_and_other_users(self):
        self.assertEqual(self.attempt_launch(gpu="1"), (True, True))
        metadata = json.loads((self.run / "provenance.json").read_text())
        self.assertEqual(metadata["code_hash"], s.EXPECTED_HASH)
        self.assertEqual(metadata["resource_check"]["compute_pids"], [999])
        self.assertEqual(self.job["status"], "running")
        self.assertEqual(self.job["attempt"], 1)

    def test_existing_run_never_overwritten(self):
        self.run.mkdir()
        with self.assertRaises(AssertionError):
            self.attempt_launch()

    def test_same_card_own_task_not_launched_twice(self):
        self.state["jobs"].append(dict(status="running", gpu="2"))
        with self.assertRaises(AssertionError):
            self.attempt_launch()

    def test_retained_gpu_three_allows_new_pool_until_four_jobs(self):
        retained = dict(status="running", gpu="3")
        self.state["jobs"].append(retained)
        self.assertEqual(s.launch_gpus(self.state), ("0", "1", "2", "5"))
        for gpu in ("0", "1", "2", "5"):
            self.assertTrue(s.can_launch(self.state, gpu))
        self.state["jobs"].extend(dict(status="running", gpu=gpu) for gpu in ("0", "2"))
        self.assertEqual(self.attempt_launch(gpu="1"), (True, True))
        self.assertEqual(len(s.active_jobs(self.state)), 4)
        self.assertFalse(s.can_launch(self.state, "5"))
        with self.assertRaises(AssertionError):
            self.attempt_launch(gpu="5")
        retained["status"] = "completed"
        self.assertEqual(s.launch_gpus(self.state), ("0", "1", "2", "5"))
        self.assertTrue(s.can_launch(self.state, "5"))
        for gpu in ("3", "4", "6", "7"):
            self.assertFalse(s.can_launch(self.state, gpu))

    def test_gpu_five_can_fill_fourth_slot_with_retained_gpu_three(self):
        self.state["jobs"].extend(dict(status="running", gpu=gpu) for gpu in ("3", "0", "2"))
        self.assertTrue(s.can_launch(self.state, "5"))
        self.assertEqual(self.attempt_launch(gpu="5"), (True, True))
        self.assertEqual(len(s.active_jobs(self.state)), 4)
        self.assertFalse(s.can_launch(self.state, "1"))

    def test_global_cap_counts_retained_gpu_three(self):
        self.state["jobs"].extend(dict(status="running", gpu=gpu) for gpu in ("3", "0", "2", "5"))
        self.assertEqual(s.MAX_CONCURRENT_TRAINING, 4)
        self.assertFalse(s.can_launch(self.state, "1"))
        with self.assertRaises(AssertionError):
            self.attempt_launch()

    def test_launching_intent_occupies_capacity_and_gpu(self):
        self.state["jobs"].extend([dict(status="running", gpu="3"),
                                   dict(status="launching", gpu="2")])
        self.assertFalse(s.can_launch(self.state, "2"))
        self.assertTrue(s.can_launch(self.state, "1"))
        self.state["jobs"].append(dict(status="launching", gpu="5"))
        self.assertTrue(s.can_launch(self.state, "1"))
        self.state["jobs"].append(dict(status="launching", gpu="0"))
        self.assertEqual(len(s.active_jobs(self.state)), 4)
        self.assertFalse(s.can_launch(self.state, "1"))
        with self.assertRaises(AssertionError):
            self.attempt_launch()

    def test_other_stage_jobs_count_towards_global_limit(self):
        self.state["jobs"].append(dict(status="running", gpu="5"))
        other = dict(jobs=[dict(status="running", gpu="3"),
                           dict(status="launching", gpu="2"),
                           dict(status="completed", gpu="4")])
        (self.control / "stage2_state.json").write_text(json.dumps(other))
        self.assertEqual(len(s.active_jobs(self.state)), 3)
        self.assertTrue(s.can_launch(self.state, "1"))
        other["jobs"].append(dict(status="launching", gpu="5"))
        (self.control / "stage2_state.json").write_text(json.dumps(other))
        self.assertEqual(len(s.active_jobs(self.state)), 4)
        self.assertFalse(s.can_launch(self.state, "1"))
        with self.assertRaises(AssertionError):
            self.attempt_launch()

    def test_current_stage_state_file_is_not_double_counted(self):
        self.state["jobs"].append(dict(status="running", gpu="5"))
        s.STATE_PATH.write_text(json.dumps(self.state))
        self.assertEqual(len(s.active_jobs(self.state)), 1)
        self.assertTrue(s.can_launch(self.state, "1"))

    def test_migration_preserves_retained_run_identity_and_attempt(self):
        retained = dict(order=2, status="running", gpu="3", pid=123,
                        process_identity="retained-start", attempt=1)
        self.state["jobs"].append(retained)
        original = dict(retained)
        for previous in (["0", "1", "4"], ["2", "3", "4"], ["2", "3", "4", "5"]):
            with self.subTest(previous=previous):
                self.state["allowed_gpus"] = previous
                s.migrate_gpu_policy(self.state)
                self.assertEqual(self.state["allowed_gpus"], ["0", "1", "2", "5"])
                self.assertEqual(self.state["max_concurrent_training"], 4)
                self.assertEqual(self.state["max_occupied_gpus"], 4)
                self.assertEqual(retained, original)
                self.assertEqual(s.launch_gpus(self.state), ("0", "1", "2", "5"))

    def test_calibrated_memory_allows_thirteen_gib_free(self):
        self.state.update(pilot=dict(calibrated=True), peak_memory_mib=4182)
        self.assertEqual(s.required_memory(self.state), 8192)
        self.assertEqual(self.attempt_launch(gpu="2", free_mib=8192), (False, False))
        self.assertEqual(self.attempt_launch(gpu="2", free_mib=13*1024), (True, True))

    def test_memory_headroom_and_bootstrap_threshold_preserved(self):
        self.state.update(pilot=dict(calibrated=True), peak_memory_mib=10000)
        self.assertEqual(s.required_memory(self.state), 12048)
        self.assertEqual(self.attempt_launch(free_mib=12048), (False, False))
        self.state["pilot"]["calibrated"] = False
        self.assertEqual(s.required_memory(self.state), 20480)
        self.assertEqual(self.attempt_launch(free_mib=13*1024), (False, False))

    def test_process_launch_resource_failure_is_recorded_and_retried(self):
        with patch.object(s, "inventory", return_value={"2": dict(uuid="GPU-test", utilization=0,
                                                                free_mib=30000, compute_pids=[])}), \
             patch.object(s, "disks", return_value={"/data": 20*s.GIB}), \
             patch.object(s.subprocess, "Popen", side_effect=OSError(12, "Cannot allocate memory")):
            self.assertFalse(s.launch(self.job, "2", self.state, {}, {"files": {}}))
        self.assertEqual(self.job["status"], "pending")
        self.assertEqual(len(self.job["failures"]), 1)
        self.assertTrue(Path(self.job["failures"][0]["archive"]).exists())

    def test_oom_preserves_attempt_and_retries_only_once(self):
        self.run.mkdir()
        (self.run / "train.log").write_text("CUDA out of memory\n")
        (self.run / "model_500.pt").write_bytes(b"preserved checkpoint")
        self.job["attempt"] = 1
        s.finish(self.job, self.state, 1)
        self.assertEqual(self.job["status"], "pending")
        archived = Path(self.job["failures"][0]["archive"])
        self.assertEqual((archived / "model_500.pt").read_bytes(), b"preserved checkpoint")
        self.assertFalse(self.run.exists())
        self.run.mkdir()
        (self.run / "train.log").write_text("CUDA out of memory\n")
        self.job["attempt"] = 2
        s.finish(self.job, self.state, 1)
        self.assertEqual(self.job["status"], "failed")
        self.assertIn("fatal_pause", self.state)
        self.assertTrue(self.run.exists())

    def test_unclassified_error_not_retried(self):
        self.run.mkdir()
        (self.run / "train.log").write_text("ValueError: configuration contract\n")
        self.job["attempt"] = 1
        s.finish(self.job, self.state, 1)
        self.assertEqual(self.job["status"], "failed")
        self.assertTrue(self.run.exists())

    def test_bad_checkpoint_hash_rejected(self):
        self.run.mkdir()
        (self.run / "model_3000.pt").write_bytes(b"checkpoint")
        (self.run / "RUN_COMPLETE.json").write_text(json.dumps(dict(method=self.job["method"], seed=101,
            iteration=3000, code_hash=s.EXPECTED_HASH, checkpoint_sha256="incorrect")))
        with self.assertRaises(AssertionError):
            s.completion(self.job)

    def completed_files(self):
        self.run.mkdir()
        checkpoint = self.run / "model_3000.pt"
        checkpoint.write_bytes(b"checkpoint")
        (self.run / "RUN_COMPLETE.json").write_text(json.dumps(dict(method=self.job["method"], seed=101,
            iteration=3000, code_hash=s.EXPECTED_HASH, checkpoint_sha256=s.sha(checkpoint))))
        (self.run / "source_manifest.json").write_text(json.dumps(dict(code_hash=s.EXPECTED_HASH)))
        (self.run / "method_v2_config.json").write_text(json.dumps(dict(
            variant=self.job["variant"], method=self.job["method"], seed=101)))
        (self.run / "q_distribution_summary.json").write_text(json.dumps(dict(
            closed=True, exact_quantiles=True, count=4096)))
        self.job.update(started_epoch=time.time()-3600, peak_memory_mib=9000, gpu="1")

    def test_incomplete_diagnostics_pause_without_retraining(self):
        self.completed_files()
        (self.run / "q_distribution_summary.json").write_text(json.dumps(dict(
            closed=False, exact_quantiles=False, count=4096)))
        with self.assertRaises(AssertionError):
            s.finish(self.job, self.state, 0)
        self.assertIn("preserve completed model", self.state["fatal_pause"])
        self.assertTrue((self.run / "model_3000.pt").exists())
        self.assertEqual(self.job["failures"], [])

    def test_launcher_failure_after_checkpoint_pauses(self):
        self.completed_files()
        with self.assertRaisesRegex(AssertionError, "Post-checkpoint"):
            s.finish(self.job, self.state, 1)
        self.assertIn("fatal_pause", self.state)
        self.assertTrue((self.run / "model_3000.pt").exists())

    def test_recovered_orphan_can_complete_with_verified_diagnostics(self):
        self.completed_files()
        s.finish(self.job, self.state, None)
        self.assertEqual(self.job["status"], "completed")

    def test_failed_archival_remains_paused(self):
        self.run.mkdir()
        (self.run / "train.log").write_text("CUDA out of memory\n")
        self.job["attempt"] = 1
        with patch.object(Path, "rename", side_effect=OSError(28, "No space left on device")):
            s.finish(self.job, self.state, 1)
        self.assertEqual(self.job["status"], "failed")
        self.assertIn("archival", self.state["fatal_pause"])
        self.assertTrue(self.run.exists())
        self.assertIn("archival_error", self.job["failures"][0])

    def test_sampling_does_not_release_complete_pilot_gate(self):
        self.run.mkdir()
        self.job.update(pid=123, peak_memory_mib=0, iteration=0)
        self.state["pilot"].update(order=1, started_epoch=time.time()-1000, samples=0)
        (self.run / "progress.json").write_text(json.dumps(dict(iteration=2999)))
        s.sample(self.job, self.state, {123: 9000})
        self.assertFalse(self.state["pilot"]["calibrated"])
        self.assertEqual(self.state["pilot"]["current_iteration"], 2999)

    def test_verified_completion_releases_pilot_gate(self):
        self.job.update(started_epoch=time.time()-3600, paused_seconds=100, peak_memory_mib=9000, gpu="1")
        self.state["pilot"].update(order=1)
        with patch.object(s, "completion", return_value=True):
            s.finish(self.job, self.state, 0)
        self.assertTrue(self.state["pilot"]["calibrated"])
        self.assertEqual(self.state["pilot"]["measured_iterations"], 3000)
        self.assertAlmostEqual(self.state["pilot"]["measured_run_seconds"], 3500, delta=2)
        self.assertTrue((self.control / "pilot_measurement.json").exists())

    def test_disk_pause_signals_only_owned_process_group(self):
        self.job.update(pid=123, process_identity="test-start", gpu="0", paused_seconds=0)
        with patch.object(s.os, "getpgid", return_value=123), patch.object(s.os, "killpg") as kill:
            s.suspend_owned(self.job, True)
            kill.assert_called_once_with(123, signal.SIGSTOP)
            s.suspend_owned(self.job, True)
            self.assertEqual(kill.call_count, 1)
            s.suspend_owned(self.job, False)
            kill.assert_called_with(123, signal.SIGCONT)
        self.job["process_identity"] = "different-owner"
        with patch.object(s.os, "killpg") as kill:
            s.suspend_owned(self.job, True)
            kill.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
