#!/usr/bin/env bash
# Prepare a fresh Colab L4 VM for mini-sglang Phase 0 verification and benchmarking.
# Run inside the Colab shell:
#   bash /content/mini-sglang/scripts/prepare_remote.sh

set -euo pipefail

SRC_DIR="${SRC_DIR:-/content/mini-sglang}"
VENV_DIR="${VENV_DIR:-/content/venvs/mini-sglang}"
CACHE_ROOT="${CACHE_ROOT:-/content/caches}"
RUNS_ROOT="${RUNS_ROOT:-/content/runs}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/ai-infra/mini-sglang}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

mkdir -p "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/flashinfer" "${CACHE_ROOT}/tvm-ffi" "${CACHE_ROOT}/triton" "${RUNS_ROOT}"

ENV_FILE="${RUNS_ROOT}/env_fingerprint.txt"
{
    echo "=== Timestamp (UTC) ==="
    date -u +"%Y-%m-%dT%H:%M:%SZ"
    echo
    echo "=== Source Commit ==="
    if [[ -f /content/SOURCE_COMMIT ]]; then
        cat /content/SOURCE_COMMIT
    else
        echo "unknown (no /content/SOURCE_COMMIT)"
    fi
    echo
    echo "=== nvidia-smi ==="
    nvidia-smi || true
    echo
    echo "=== nvcc --version ==="
    nvcc --version || echo "nvcc not found"
    echo
    echo "=== nsys ==="
    nsys --version || echo "nsys not found"
    nsys status --environment || true
    echo
    echo "=== Disk Usage ==="
    df -h /content /content/drive 2>/dev/null || df -h /content
} | tee "${ENV_FILE}"

if [[ -d /content/drive/MyDrive ]]; then
    echo "[INFO] Initializing Drive persistence directories at ${DRIVE_ROOT}"
    mkdir -p "${DRIVE_ROOT}/models" "${DRIVE_ROOT}/envs" "${DRIVE_ROOT}/caches" "${DRIVE_ROOT}/runs"
else
    echo "[WARN] Google Drive not mounted at /content/drive/MyDrive. Run 'colab drivemount -s infra' from WSL2."
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[INFO] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
fi

if [[ ! -d "${VENV_DIR}" ]]; then
    echo "[INFO] Creating virtual environment at ${VENV_DIR} (Python ${PYTHON_VERSION})..."
    uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
fi

export VIRTUAL_ENV="${VENV_DIR}"
export PATH="${VENV_DIR}/bin:${PATH}"
export HF_HOME="${CACHE_ROOT}/huggingface"
export FLASHINFER_WORKSPACE_DIR="${CACHE_ROOT}/flashinfer"
export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"

echo "[INFO] Installing mini-sglang editable from ${SRC_DIR}..."
uv pip install -e "${SRC_DIR}"

FREEZE_FILE="${RUNS_ROOT}/pip_freeze.txt"
uv pip freeze > "${FREEZE_FILE}"
echo "[INFO] Saved package freeze to ${FREEZE_FILE}"

if [[ -d "${DRIVE_ROOT}/envs" ]]; then
    STAMP="$(date -u +%Y%m%d-%H%M%S)"
    cp "${ENV_FILE}" "${DRIVE_ROOT}/envs/env_fingerprint_${STAMP}.txt"
    cp "${FREEZE_FILE}" "${DRIVE_ROOT}/envs/pip_freeze_${STAMP}.txt"
    echo "[INFO] Backed up environment fingerprint and pip freeze to Drive."
fi

echo "[INFO] Running minimal import & CUDA/FP8 smoke check..."
uv run --active --no-project python - <<'PY'
import torch
import flashinfer
import minisgl

print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Device:", torch.cuda.get_device_name(0), "CC:", torch.cuda.get_device_capability(0))
print("FlashInfer:", getattr(flashinfer, "__version__", "unknown"))
print("minisgl:", minisgl.__file__)
x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
x_fp8 = x.to(torch.float8_e4m3fn)
print("FP8 cast smoke OK:", x_fp8.dtype, x_fp8.shape)
PY

cat <<EOF

[DONE] Environment ready. Export these in your shell before running experiments:

  export VIRTUAL_ENV="${VENV_DIR}"
  export PATH="${VENV_DIR}/bin:\${PATH}"
  export HF_HOME="${CACHE_ROOT}/huggingface"
  export FLASHINFER_WORKSPACE_DIR="${CACHE_ROOT}/flashinfer"
  export TRITON_CACHE_DIR="${CACHE_ROOT}/triton"
EOF
