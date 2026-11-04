#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: install Conda and make the conda command available first." >&2
    exit 1
fi

cd -- "$PROJECT_ROOT"
exec conda run --no-capture-output --name BKMS2 python -m embedder.prepare_data "$@"
