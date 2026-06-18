import time

import pytest

from ara.core.parallel import ParallelResult, run_parallel


class TestRunParallel:
    def test_successful_tasks(self):
        tasks = [
            ("agent_a", lambda: "result_a"),
            ("agent_b", lambda: "result_b"),
        ]
        results = run_parallel(tasks, max_workers=2)
        assert len(results) == 2
        names = {r.agent_name for r in results}
        assert names == {"agent_a", "agent_b"}
        assert all(r.success for r in results)

    def test_failing_task(self):
        def fail():
            raise RuntimeError("agent crashed")

        tasks = [
            ("good", lambda: "ok"),
            ("bad", fail),
        ]
        results = run_parallel(tasks, max_workers=2)
        assert len(results) == 2

        good = next(r for r in results if r.agent_name == "good")
        bad = next(r for r in results if r.agent_name == "bad")
        assert good.success
        assert good.response == "ok"
        assert not bad.success
        assert "crashed" in bad.error

    def test_empty_tasks(self):
        results = run_parallel([], max_workers=2)
        assert results == []

    def test_parallel_result_fields(self):
        r = ParallelResult(agent_name="test", response="data", success=True)
        assert r.agent_name == "test"
        assert r.error is None

    def test_concurrent_execution(self):
        def slow_task():
            time.sleep(0.1)
            return "done"

        tasks = [(f"agent_{i}", slow_task) for i in range(4)]
        start = time.time()
        results = run_parallel(tasks, max_workers=4)
        elapsed = time.time() - start

        assert len(results) == 4
        assert all(r.success for r in results)
        assert elapsed < 0.5
