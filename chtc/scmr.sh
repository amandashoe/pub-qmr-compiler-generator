#!/bin/bash
# Executable run by each HTCondor job. run-scir is prebuilt into the docker
# image (at /usr/local/bin/run-scir), so this just drives one (circuit, arch,
# config) run via runner.py.
set -euo pipefail

echo "job args: $@"
echo "host: $(hostname)  cpus: $(nproc)"

echo "== running solver =="
python3 runner.py "$@"
