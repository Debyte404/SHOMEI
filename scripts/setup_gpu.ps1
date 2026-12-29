$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (!(Test-Path .venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
New-Item -ItemType Directory -Force .cache\tmp, .cache\pip, .cache\torch | Out-Null
$env:TEMP=(Resolve-Path .cache\tmp).Path
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR=(Resolve-Path .cache\pip).Path
$wheel='.cache\wheels\torch-2.10.0+cu130-cp312-cp312-win_amd64.whl'
$torch='torch==2.10.0'
if (Test-Path $wheel) {
    $hash=(Get-FileHash -LiteralPath $wheel -Algorithm SHA256).Hash
    if ($hash -ne '224649fa0ab181ec483cc368e3303dda1760e4ba31bea806b88979f855436aaa') { throw 'Cached torch wheel checksum mismatch' }
    $torch=$wheel
}
& .venv\Scripts\python.exe -m pip install $torch torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130 --progress-bar off
if ($LASTEXITCODE -ne 0) { throw 'GPU dependencies failed' }
& .venv\Scripts\python.exe -m pip install -e '.[plot]' --progress-bar off
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed' }
& .venv\Scripts\python.exe -c "import torch, torchvision; assert torch.cuda.is_available(); x=torch.randn(128,128,device='cuda'); print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.get_device_name(0),(x@x).sum().item())"
if ($LASTEXITCODE -ne 0) { throw 'CUDA smoke test failed' }
