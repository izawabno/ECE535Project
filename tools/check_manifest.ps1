# check_manifest.ps1
# Confirms every file in this folder is byte-for-byte the version listed in MANIFEST.txt.
# Run from this folder:  powershell -ExecutionPolicy Bypass -File tools\check_manifest.ps1

$Bundle = Split-Path $PSScriptRoot -Parent
$bad = 0
Get-Content (Join-Path $Bundle "MANIFEST.txt") | ForEach-Object {
    $hash, $path = $_ -split '  ', 2
    $file = Join-Path $Bundle $path
    if (-not (Test-Path $file)) { Write-Host "MISSING $path"; $bad++ }
    elseif ((Get-FileHash $file -Algorithm SHA256).Hash -ne $hash) { Write-Host "CHANGED $path"; $bad++ }
}
if ($bad) { Write-Host "$bad problem(s). Get a fresh copy of the folder."; exit 1 }
Write-Host "All files match MANIFEST.txt."
