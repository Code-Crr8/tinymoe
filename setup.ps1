# One-time setup for training on this PC (Windows, NVIDIA GPU).
#   .\setup.ps1
# Creates .venv in this folder (nothing is installed system-wide), installs PyTorch with CUDA,
# numpy and tokenizers, then runs the GPU check. Needs Python 3.10+ on PATH.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { throw "Python was not found. Install Python 3.10+ from python.org and tick 'Add to PATH'." }
if (-not (Test-Path .venv)) { & $py.Source -m venv .venv }
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
# CUDA 12.8 wheels run on current NVIDIA drivers; a plain "pip install torch" would give the CPU-only build.
& $vpy -m pip install torch --index-url https://download.pytorch.org/whl/cu128
& $vpy -m pip install numpy tokenizers
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
& $vpy -m tinymoe.lm.gpucheck
