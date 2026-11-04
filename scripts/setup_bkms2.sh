#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "Error: install Conda and make the conda command available first." >&2
    exit 1
fi

if conda run --name BKMS2 python -c 'pass' >/dev/null 2>&1; then
    conda env update --name BKMS2 --file "${PROJECT_ROOT}/environment.yaml"
else
    conda env create --name BKMS2 --file "${PROJECT_ROOT}/environment.yaml"
fi

# The cu130 wheel supplies the CUDA runtime; a separate toolkit is not needed.
# Official builds: https://pytorch.org/get-started/previous-versions/#v2-10-0
# CUDA 13.x driver requirement:
# https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
conda run --no-capture-output --name BKMS2 python -c '
import sys
import pandas
import pytest
import torch
import yaml

if sys.version_info[:2] != (3, 12):
    raise SystemExit("BKMS2 requires Python 3.12.")
if torch.__version__ != "2.10.0+cu130" or torch.version.cuda != "13.0":
    raise SystemExit("BKMS2 requires torch 2.10.0+cu130 (CUDA runtime 13.0).")

print(f"Python: {sys.version.split()[0]}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA runtime: {torch.version.cuda}")
available = torch.cuda.is_available()
print(f"CUDA available: {available}")
if available:
    values = torch.ones((2, 2), device="cuda")
    result = values @ values
    torch.cuda.synchronize()
    if not torch.equal(result.cpu(), torch.full((2, 2), 2.0)):
        raise SystemExit("CUDA matrix multiplication verification failed.")
    print(f"GPU: {torch.cuda.get_device_name(0)} (CUDA computation passed)")
else:
    print("GPU execution was not verified on this host. Use a compatible GPU node with an NVIDIA R580+ driver.")
'

echo "BKMS2 environment is ready. Prepare data with: bash scripts/run_embedder.sh"
