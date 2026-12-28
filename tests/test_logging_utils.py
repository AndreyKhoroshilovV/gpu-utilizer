"""Logging configuration and contextual messages without changing pytest's loggers."""

import logging
from types import SimpleNamespace

import pytest

from gpu_utilizer.utils import logging_utils


@pytest.fixture
def isolated_logging(monkeypatch):
    root = logging.RootLogger(logging.WARNING)
    manager = logging.Manager(root)
    root.manager = manager
    local = SimpleNamespace(**vars(logging))
    local.getLogger = lambda name=None: manager.getLogger(name) if name else root
    local.info = root.info
    monkeypatch.setattr(logging_utils, "logging", local)
    try:
        yield root
    finally:
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()


def test_setup_replaces_handlers_and_scopes_verbosity(isolated_logging, capsys):
    root = isolated_logging
    root.addHandler(logging.NullHandler())
    logging_utils.setup_logging("debug")
    assert len(root.handlers) == 1
    assert root.level == logging.DEBUG
    assert root.manager.getLogger("gpu_utilizer").level == logging.DEBUG
    for name in ("urllib3", "httpx"):
        assert root.manager.getLogger(name).level == logging.WARNING
    for name in ("uvicorn", "fastapi"):
        assert root.manager.getLogger(name).level == logging.INFO
    assert "Logging configured: level=debug" in capsys.readouterr().out


def test_file_rotation_and_console_filtering(isolated_logging, tmp_path, capsys):
    path = tmp_path / "logs" / "worker.log"
    logging_utils.setup_logging(
        "WARNING",
        str(path),
        "%(levelname)s %(message)s",
        max_file_size=20,
        backup_count=1,
    )
    isolated_logging.info("filtered")
    for index in range(3):
        isolated_logging.warning("batch %d", index)
    assert capsys.readouterr().out.splitlines() == [
        "WARNING batch 0",
        "WARNING batch 1",
        "WARNING batch 2",
    ]
    assert path.read_text().strip() == "WARNING batch 2"
    assert (path.parent / "worker.log.1").read_text().strip() == "WARNING batch 1"
    assert not (path.parent / "worker.log.2").exists()


def test_context_override_is_local_and_preserves_record_metadata(caplog):
    name = "test.context"
    caplog.set_level(logging.DEBUG, logger=name)
    base = logging_utils.get_context_logger(name)
    agent = base.with_context(agent="east", gpu=0)
    job = agent.with_context(gpu=1, job="abc")
    base.debug("starting")
    job.info("ready", extra={"attempt": 2})
    agent.warning("warm")
    job.error("failed")
    base.critical("offline")
    assert [
        r.attempt
        for r in caplog.records
        if r.name == name and r.levelno == logging.INFO
    ] == [2]
    assert [
        (level, msg) for source, level, msg in caplog.record_tuples if source == name
    ] == [
        (logging.DEBUG, "starting"),
        (logging.INFO, "[agent=east gpu=1 job=abc] ready"),
        (logging.WARNING, "[agent=east gpu=0] warm"),
        (logging.ERROR, "[agent=east gpu=1 job=abc] failed"),
        (logging.CRITICAL, "offline"),
    ]
