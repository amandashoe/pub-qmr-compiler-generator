# syntax=docker/dockerfile:1.7
#
# Build context must be the REPO ROOT (this Dockerfile COPYs ../builtin etc.):
#   docker build --platform linux/amd64 -f chtc/Dockerfile -t scmr-bench:latest .
#
# The run-scir binary is compiled here and baked into the image at /usr/local/bin,
# so CHTC jobs neither transfer the source nor build anything.

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim
# Install the project into `/app`
WORKDIR /app

# Enable bytecode compilation
ENV UV_COMPILE_BYTECODE=1

# Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy

# Ensure installed tools can be executed out of the box
ENV UV_TOOL_BIN_DIR=/usr/local/bin

# Install the project's dependencies using the lockfile and settings
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=chtc/uv.lock,target=uv.lock \
    --mount=type=bind,source=chtc/pyproject.toml,target=pyproject.toml \
    uv sync --locked  --no-dev

# Place executables in the environment at the front of the path
ENV PATH="/app/.venv/bin:$PATH"

# Install the Rust toolchain (cargo) to build run-scir.
# build-essential provides the C linker native crates need; git is required for
# the vf2 git dependency of the `solver` crate.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:/app/.venv/bin:$PATH
# 1.89 (>= 1.85) is required: some transitive deps (e.g. clap_lex) use edition 2024.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.89.0

# Build run-scir from the workspace source and install it onto PATH.
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY builtin ./builtin
COPY solver ./solver
COPY generator ./generator
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo build --release --bin run-scir --locked \
    && cp target/release/run-scir /usr/local/bin/run-scir

WORKDIR /app
CMD ["bash", "-l"]