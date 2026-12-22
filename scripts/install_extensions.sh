#!/usr/bin/env bash
                                                                       
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -m pip install --no-build-isolation ./src/model/encoder/submodules/simple-knn
"$PYTHON_BIN" -m pip install --no-build-isolation ./src/ops
"$PYTHON_BIN" -m pip install --no-build-isolation ./src/third_party/localagg
"$PYTHON_BIN" -m pip install --no-build-isolation ./src/third_party/langsplat-rasterization
(cd src/third_party/MinkowskiEngine && "$PYTHON_BIN" setup.py install --blas=openblas)
