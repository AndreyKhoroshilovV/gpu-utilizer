"""Contract examples for the reference model, independent of either driver."""

import pytest

from tests.stateful_model import OPERATIONS, JobModel


def _play(model, commands):
    for op in commands.split():
        assert model.step(op) == "ok", op
    return model.snapshot()["jobs"][-1]


def test_lease_boundary_and_recovery_are_distinct():
    model = JobModel()
    assert model.snapshot() == {"jobs": [], "attempts": 0}
    _play(model, "submit claim")
    model.advance(model.lease_ticks - 1)
    _play(model, "renew restart")
    model.advance(1)
    assert model.step("recover") == "reject"
    model.advance(model.lease_ticks - 1)
    expired = model.snapshot()
    job = expired["jobs"][0]
    assert (job["status"], job["owner"], job["live"]) == ("running", 1, False)
    for op in ("renew", "progress", "success", "failure", "yield", "claim", "clear"):
        assert model.step(op) == "reject"
        assert model.snapshot() == expired
    replacement = _play(model, "recover claim")
    assert replacement["owner"] == 2 and replacement["retries"] == 1
    for op in ("stale_renew", "stale_progress", "stale_success", "stale_yield"):
        assert model.step(op) == "reject"
        assert model.snapshot()["jobs"] == [replacement]
    final = _play(model, "success")
    assert final["value"] == 2 and final["progress"] == 1
    assert expired["jobs"][0]["owner"] == 1


@pytest.mark.parametrize(
    "tail", ["cancel", "success", "fatal", "expire recover claim failure"]
)
def test_terminal_state_is_immutable(tail):
    model = JobModel()
    _play(model, f"submit claim {tail}")
    frozen = model.snapshot()
    outcomes = {
        "read": "ok",
        "restart": "ok",
        "submit": "duplicate",
        "conflict": "conflict",
    }
    for op in OPERATIONS:
        if op == "retry" and frozen["jobs"][0]["dead"]:
            continue
        assert model.step(op) == outcomes.get(op, "reject"), op
        assert model.snapshot() == frozen


@pytest.mark.parametrize("ordering", ["expire recover cancel", "expire cancel"])
def test_cancellation_prevents_another_claim(ordering):
    model = JobModel()
    final = _play(model, "submit claim " + ordering)
    assert final["status"] == "cancelled" and not final["dead"]
    assert final["retries"] == int("recover" in ordering)
    assert model.step("recover") == model.step("claim") == "reject"


def test_only_yield_commits_a_checkpoint():
    model = JobModel()
    transient = _play(model, "submit claim progress checkpoint")
    assert transient["progress"] == 0.75 and transient["saved"] is None
    fresh = _play(model, "timeout claim")
    assert fresh["progress"] is fresh["saved"] is None
    saved = _play(model, "checkpoint yield claim progress checkpoint release")
    assert (saved["progress"], saved["saved"], saved["retries"]) == (0.5, 2, 1)
    reset = _play(model, "claim yield")
    assert reset["progress"] is reset["saved"] is None


@pytest.mark.parametrize(
    "ending,code",
    [
        ("failure", "TASK_EXECUTION_FAILED"),
        ("timeout", "TASK_TIMEOUT"),
        ("expire recover", "WORKER_LOST"),
    ],
)
def test_replay_preserves_the_original_result_and_uses_a_new_attempt(ending, code):
    model = JobModel()
    old = _play(
        model, f"submit claim checkpoint yield claim failure claim progress {ending}"
    )
    assert old["dead"] and old["code"] == code and old["progress"] == 0.75
    replay = _play(model, "retry")
    assert model.snapshot()["jobs"][0] == {**old, "dead": False}
    assert (replay["saved"], replay["progress"], replay["retries"]) == (1, 0.5, 0)
    assert model.step("submit") == "duplicate"
    assert model.step("conflict") == "conflict"
    _play(model, "claim")
    assert model.step("stale_failure") == "reject"
    assert _play(model, "success")["value"] == 4
    assert model.snapshot()["attempts"] == 4
