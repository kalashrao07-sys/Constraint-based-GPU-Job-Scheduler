"""Autoscaler tests: scale up on waiting jobs, down when idle, keep real GPUs, respect the maximum."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from e2_persistence import Repository  # noqa: E402
from e3_runtime import autoscaler  # noqa: E402


class AutoscalerTests(unittest.TestCase):
    def setUp(self):
        self.repo = Repository(os.path.join(tempfile.mkdtemp(), "t.db"))
        self.repo.init()
        self.u = self.repo.create_user("u", "pw", "submitter")
        self.real = self.repo.add_gpu("REAL", "RTX 2050", 4, is_simulated=0)
        self.st = {}

    def jobs(self, n):
        return [self.repo.submit_job(self.u, "matmul", 1, 5, 3, now=i) for i in range(n)]

    def elastic_on(self):
        return [g for g in self.repo.list_all_gpus()
                if g["name"].startswith("ELASTIC-") and g["status"] == "active"]

    def test_scales_up_when_jobs_wait_and_respects_maximum(self):
        self.jobs(3)
        t = 1000.0
        for _ in range(10):
            autoscaler.step(self.repo, self.st, t)
            t += 10
        self.assertEqual(len(self.elastic_on()), autoscaler.MAX_NODES)

    def test_no_scale_up_below_threshold(self):
        self.jobs(2)
        self.assertIsNone(autoscaler.step(self.repo, self.st, 1000.0))
        self.assertEqual(self.elastic_on(), [])

    def test_scales_down_after_idle_and_keeps_real_gpu(self):
        self.jobs(3)
        autoscaler.step(self.repo, self.st, 1000.0)
        self.assertEqual(len(self.elastic_on()), 1)
        for j in self.repo.list_open_jobs():
            self.repo.cancel_job(j["job_id"], self.u)
        autoscaler.step(self.repo, self.st, 1010.0)  # the idle clock starts here
        self.assertEqual(len(self.elastic_on()), 1)
        msg = autoscaler.step(self.repo, self.st, 1010.0 + autoscaler.IDLE_S + 1)
        self.assertIn("-1 node", msg)
        self.assertEqual(self.elastic_on(), [])
        self.assertTrue(any(g["gpu_id"] == self.real and g["status"] == "active"
                            for g in self.repo.list_all_gpus()))

    def test_switched_off_node_is_reused_not_duplicated(self):
        self.jobs(3)
        autoscaler.step(self.repo, self.st, 1000.0)
        for j in self.repo.list_open_jobs():
            self.repo.cancel_job(j["job_id"], self.u)
        autoscaler.step(self.repo, self.st, 1010.0)
        autoscaler.step(self.repo, self.st, 1100.0)
        self.jobs(3)
        autoscaler.step(self.repo, self.st, 1200.0)
        self.assertEqual(len([g for g in self.repo.list_all_gpus() if g["name"].startswith("ELASTIC-")]), 1)
        self.assertEqual(self.repo.check_consistency(), [])


if __name__ == "__main__":
    unittest.main()
