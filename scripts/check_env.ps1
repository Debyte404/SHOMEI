# Read-only Windows environment inventory. No install, no PATH modifications.
Write-Host "SHOMEI environment diagnostics"
Get-Command python,py,nvcc,nvidia-smi -ErrorAction SilentlyContinue |
  Select-Object Name, Source | Format-Table -AutoSize
Write-Host "CUDA_PATH: $env:CUDA_PATH"
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
}
if (Get-Command nvcc -ErrorAction SilentlyContinue) { nvcc --version }
$interpreter = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $interpreter)) {
  $interpreter = (Get-Command python -ErrorAction SilentlyContinue).Source
}
if ($interpreter) {
  & $interpreter -c "import sys,importlib.util; print(sys.executable, sys.version); print('numpy:', bool(importlib.util.find_spec('numpy'))); print('torch:', bool(importlib.util.find_spec('torch')))"
  & $interpreter -c "import importlib.util; import sys; sys.exit(0) if importlib.util.find_spec('torch') is None else None; import torch; print('torch',torch.__version__,'CUDA',torch.version.cuda,'available',torch.cuda.is_available())"
}
