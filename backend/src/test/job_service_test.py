import threading
import time

from src.services.rag.job_service import JobRunner


def wait_for_status(runner, status, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        snapshot = runner.snapshot()
        if snapshot["status"] == status:
            return snapshot
        time.sleep(0.01)
    raise AssertionError(f"status {status!r} não alcançado: {runner.snapshot()}")


def test_initial_state_is_idle():
    assert JobRunner().snapshot() == {"status": "idle"}


def test_job_runs_in_background_and_stores_the_result():
    runner = JobRunner()

    started = runner.start("index", lambda n: {"processed": n}, n=5)

    assert started is True
    snapshot = wait_for_status(runner, "done")
    assert snapshot["job"] == "index"
    assert snapshot["result"] == {"processed": 5}
    assert snapshot["finished_at"] >= snapshot["started_at"]


def test_second_job_is_rejected_while_one_is_running():
    runner = JobRunner()
    release = threading.Event()
    runner.start("w2v", release.wait)

    assert runner.snapshot()["status"] == "running"
    assert runner.start("index", lambda: None) is False
    assert runner.snapshot()["job"] == "w2v"          # o primeiro continua sendo o ativo

    release.set()
    wait_for_status(runner, "done")


def test_new_job_is_accepted_after_the_previous_one_finishes():
    runner = JobRunner()
    runner.start("w2v", lambda: "a")
    wait_for_status(runner, "done")

    assert runner.start("index", lambda: "b") is True
    snapshot = wait_for_status(runner, "done")
    assert snapshot["job"] == "index"
    assert snapshot["result"] == "b"


def test_errors_are_captured_with_message_and_traceback():
    runner = JobRunner()

    def failing():
        raise ValueError("falhou de propósito")

    runner.start("index", failing)

    snapshot = wait_for_status(runner, "error")
    assert "falhou de propósito" in snapshot["error"]
    assert "ValueError" in snapshot["trace"]
    assert runner.start("index", lambda: None) is True      # erro não trava o runner