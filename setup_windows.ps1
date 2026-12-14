# One-time setup on Windows: workspace venv + numpy-grad checkout (no admin,
# nothing system-wide). Re-running is safe.
#   powershell -ExecutionPolicy Bypass -File setup_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv\Scripts\python.exe)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --quiet numpy
# Optional: OpenCL GPU training (train.py falls back to CPU without it).
.\.venv\Scripts\python.exe -m pip install --quiet pyopencl
if (-not (Test-Path .deps\numpy-grad\numpy_grad)) {
    git clone --quiet https://github.com/ryansoq/numpy-grad.git .deps\numpy-grad
}
.\.venv\Scripts\python.exe -c "import train, numpy; print('ok: numpy', numpy.__version__)"
