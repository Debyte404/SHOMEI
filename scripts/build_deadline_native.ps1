param(
    [string]$OutputPath = '.cache/deadline_native/rigid_batch.dll'
)

$ErrorActionPreference = 'Stop'
$sourcePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../shomei/native/rigid_batch.c')).Path
$dllPath = [IO.Path]::GetFullPath($OutputPath)
$buildDirectory = Split-Path -Parent $dllPath
New-Item -ItemType Directory -Force -Path $buildDirectory | Out-Null

$programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
$vswhere = Join-Path $programFilesX86 'Microsoft Visual Studio/Installer/vswhere.exe'
$vsInstall = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    throw 'Install the Visual Studio x64 C++ Build Tools or use a benchmark without the native sampler.'
}
Import-Module (Join-Path $vsInstall 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vsInstall -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'

Push-Location -LiteralPath $buildDirectory
try {
    & cl.exe /nologo /O2 /fp:precise /std:c11 /W4 /LD $sourcePath /link "/OUT:$dllPath"
    if ($LASTEXITCODE -ne 0) {
        throw "Native scorer compilation failed with code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
