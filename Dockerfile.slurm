# Disposable single-node Slurm for tests. Never use as a production controller.
FROM ghcr.io/astral-sh/uv:0.9.2 AS uv
FROM python:3.11-slim-trixie AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    munge slurmctld slurmd slurm-client slurmdbd slurm-wlm-mysql-plugin mariadb-server redis-server \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home tester

WORKDIR /build
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --group coverage --no-install-project

FROM dependencies AS cluster
COPY PYPI.md LICENSE ./
COPY gpu_utilizer/ ./gpu_utilizer/
RUN uv sync --locked --group coverage --no-editable
COPY scripts/check_coverage.py ./scripts/
COPY tests/slurm/ /opt/cluster/
COPY tests/test_slurm_cluster.py /opt/cluster/
RUN sed -i 's/\r$//' /opt/cluster/*.sh \
    && chmod +x /opt/cluster/prolog.sh \
    && cp /opt/cluster/slurm_probe.py "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/"
WORKDIR /home/tester
ENTRYPOINT ["/bin/bash", "/opt/cluster/start.sh"]
