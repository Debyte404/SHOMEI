$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
New-Item -ItemType Directory -Force data | Out-Null
$sets=@(
    @{Name='redwood'; Archive='SampleRedwoodRGBDImages.zip'; Release='20220301-data'; MD5='43971c5f690c9cfc52dda8c96a0140ee'},
    @{Name='fountain'; Archive='SampleFountainRGBDImages.zip'; Release='20220201-data'; MD5='c6c1b2171099f571e2a78d78675df350'}
)
foreach ($set in $sets) {
    $file=Join-Path data $set.Archive
    $dest=Join-Path data $set.Name
    if (!(Test-Path $file)) {
        $url="https://github.com/isl-org/open3d_downloads/releases/download/$($set.Release)/$($set.Archive)"
        curl.exe -L --fail --show-error $url -o $file
        if ($LASTEXITCODE -ne 0) {throw "Download failed: $($set.Name)"}
    }
    if ((Get-FileHash $file -Algorithm MD5).Hash -ne $set.MD5) {throw "Checksum mismatch: $file"}
    if (!(Test-Path $dest)) {Expand-Archive -LiteralPath $file -DestinationPath $dest}
    Write-Output "Verified: $dest"
}
