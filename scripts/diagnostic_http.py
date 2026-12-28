"""HTTP helpers shared by the standalone queue diagnostic scripts."""

import httpx


def get_json(base_url: str, path: str) -> dict | None:
    """Return a successful JSON object, or None for an unavailable endpoint."""
    try:
        response = httpx.get(f"{base_url}/{path}", timeout=5)
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict):
                return data
    except (httpx.HTTPError, ValueError):
        return None
    return None


def recent_jobs(base_url: str, limit: int) -> list:
    """Read the most recent jobs from a diagnostic server."""
    data = get_json(base_url, f"jobs?limit={limit}")
    jobs = data.get("jobs") if data else None
    if not isinstance(jobs, list):
        return []
    return [job for job in jobs if isinstance(job, dict)]


def submit(
    base_url: str, payload: dict, *, timeout: int = 10, raw_error: bool = False
) -> dict:
    """Submit one diagnostic request, preserving the batch tools' error format."""
    try:
        response = httpx.post(f"{base_url}/jobs", json=payload, timeout=timeout)
        if response.status_code == 200:
            data = response.json()
            if not isinstance(data, dict) or not data.get("job_id"):
                return {"success": False, "error": "Missing job ID in server response"}
            return {"success": True, "job_id": data["job_id"]}
        if raw_error:
            return {
                "success": False,
                "status": response.status_code,
                "error": response.text,
            }
        return {
            "success": False,
            "error": f"HTTP {response.status_code}: {response.text[:100]}",
        }
    except (httpx.HTTPError, ValueError) as exc:
        return {"success": False, "error": str(exc)}
