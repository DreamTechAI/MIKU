#!/usr/bin/env bash
# Compile and cache the MIKU visibility kernel without accessing model weights.
set -euo pipefail
MIKU_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
MIKU_PYTHON=${MIKU_PYTHON:-python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$(dirname -- "$MIKU_PYTHON"):$CUDA_HOME/bin:$PATH"
# PyTorch detects the visible GPU architecture; set TORCH_CUDA_ARCH_LIST to override.
export MAX_JOBS=${MAX_JOBS:-4}
export PYTHONPATH="$MIKU_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$MIKU_PYTHON" -c 'from miku.surface.raster import native_module; print(native_module().__file__)'
