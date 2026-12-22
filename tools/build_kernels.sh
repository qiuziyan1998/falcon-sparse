#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh first}"
: "${1:?Usage: bash tools/build_kernels.sh SOC_VERSION [BUILD_DIR]}"
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build=${2:-"$root/build/resident"}
py=${PYTHON:-python3}
prefix=$("$py" -c 'import torch; print(torch.utils.cmake_prefix_path)')
npu=$("$py" -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch_npu").origin).parent)')
cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="$1" \
    -DPython3_EXECUTABLE="$(command -v "$py")" -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" \
    -DTORCH_NPU_PATH="$npu" -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$build" --target falcon_sparse_ops --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
cmake --install "$build" --prefix "$root/src/falcon_sparse/_native"
PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" "$py" -c \
    'import torch_npu; from falcon_sparse.backends.ascend.resident import load_kernels; load_kernels()'
