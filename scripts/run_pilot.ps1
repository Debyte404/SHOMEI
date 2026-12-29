$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$python='.venv\Scripts\python.exe'
& $python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
& $python -m shomei.learned_benchmark --dataset redwood --data data/redwood --output results/redwood_gpu
if ($LASTEXITCODE -ne 0) { throw 'Redwood pilot failed' }
& $python -m shomei.learned_benchmark --dataset fountain --data data/fountain --max-pairs 12 --output results/fountain_gpu
if ($LASTEXITCODE -ne 0) { throw 'Fountain pilot failed' }
