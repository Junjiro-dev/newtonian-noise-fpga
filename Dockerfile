FROM ubuntu:24.04

ARG OSS_CAD_SUITE_TAG=2026-11-09

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl make python3.12 libpython3.12t64 gcc libc6-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://github.com/YosysHQ/oss-cad-suite-build/releases/download/${OSS_CAD_SUITE_TAG}/oss-cad-suite-linux-x64-$(echo ${OSS_CAD_SUITE_TAG} | tr -d -).tgz" \
    | tar -xz -C /opt
ENV PATH=/opt/oss-cad-suite/bin:$PATH

# g++ for Verilator (da4ml emulation) and hls4ml C simulation
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.28 /uv /uvx /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_PYTHON_DOWNLOADS=never

COPY pyproject.toml uv.lock .python-version README.md /tmp/deps/
RUN cd /tmp/deps && uv sync --frozen --no-install-project --no-cache && chmod -R a+rwX /opt/venv

WORKDIR /work
