"""Exercise the HTTP diagnostics without a running GPU service."""

from unittest.mock import Mock

import httpx
import pytest

from scripts import diagnostic_http

BASE = "http://localhost:8000"


def test_submit_job_and_timeout(monkeypatch):
    """Send the original payload and propagate the caller's timeout."""
    post = Mock(return_value=httpx.Response(200, json={"job_id": "j"}))
    monkeypatch.setattr(httpx, "post", post)
    payload = {"task": {"model": "demo"}}
    assert diagnostic_http.submit(BASE, payload, timeout=30) == {
        "success": True,
        "job_id": "j",
    }
    post.assert_called_once_with(f"{BASE}/jobs", json=payload, timeout=30)


def test_submission_error_formats(monkeypatch):
    """Keep full errors for debugging and bound messages for batch reports."""
    detail = "busy" * 50
    post = Mock(return_value=httpx.Response(429, text=detail))
    monkeypatch.setattr(httpx, "post", post)
    assert diagnostic_http.submit(BASE, {}) == {
        "success": False,
        "error": f"HTTP 429: {detail[:100]}",
    }
    assert diagnostic_http.submit(BASE, {}, raw_error=True) == {
        "success": False,
        "status": 429,
        "error": detail,
    }


@pytest.mark.parametrize("body", [b"invalid", b"[]", b"{}", b'{"job_id": null}'])
def test_invalid_success_response(monkeypatch, body):
    """Malformed success responses cannot be counted as accepted jobs."""
    monkeypatch.setattr(
        httpx, "post", Mock(return_value=httpx.Response(200, content=body))
    )
    assert not diagnostic_http.submit(BASE, {})["success"]


def test_recent_jobs(monkeypatch):
    """Report job objects only and tolerate server, network and JSON errors."""
    get = Mock(
        side_effect=[
            httpx.Response(200, json={"jobs": [{"job_id": "one"}, None]}),
            httpx.Response(503),
            httpx.ConnectError("offline"),
            httpx.Response(200, text="invalid"),
            httpx.Response(200, json={"jobs": "not a list"}),
        ]
    )
    monkeypatch.setattr(httpx, "get", get)
    assert diagnostic_http.recent_jobs(BASE, 10) == [{"job_id": "one"}]
    get.assert_called_once_with(f"{BASE}/jobs?limit=10", timeout=5)
    for _ in range(4):
        assert diagnostic_http.recent_jobs(BASE, 10) == []


def test_programming_errors_are_visible(monkeypatch):
    """Allow the caller to distinguish a script bug from an offline service."""
    monkeypatch.setattr(
        httpx, "get", Mock(side_effect=TypeError("unexpected argument"))
    )
    with pytest.raises(TypeError, match="unexpected argument"):
        diagnostic_http.get_json(BASE, "status")
