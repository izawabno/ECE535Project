# run_eval.ps1
# Runs eval_tasks.py until every episode is done, restarting it if Isaac Sim stops early.
# Finished episodes are kept, so each restart continues where the last one stopped.
#
# The OpenVLA server (openvla\openvla_server_eval.py) must already be running in another window.
#
# -Step is the checkpoint step the server must be serving (default 1500). The test refuses any other.
# Name the label <precision>_rbg_<step>, e.g. 8bit_rbg_1000.
#
# Example, from this folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File tools\run_eval.ps1 -IsaacSim C:\Users\you\isaacsim -Label 8bit_rbg_1000 -Precision 8bit -Step 1000 -Episodes 30

param(
    [Parameter(Mandatory = $true)][string]$IsaacSim,
    [Parameter(Mandatory = $true)][string]$Label,
    [Parameter(Mandatory = $true)][ValidateSet("4bit", "8bit")][string]$Precision,
    [int]$Step = 1500,
    [int]$Episodes = 20,
    [int]$Tries = 5
)

$Bundle = Split-Path $PSScriptRoot -Parent
$Eval = Join-Path $Bundle "isaac\vla_training\eval_tasks.py"
$Marker = Join-Path $Bundle "results\$Label.complete"
$Python = Join-Path $IsaacSim "python.bat"
if (-not (Test-Path $Python)) { Write-Host "python.bat not found in $IsaacSim"; exit 1 }

Push-Location $IsaacSim
try {
    for ($i = 1; $i -le $Tries; $i++) {
        Write-Host "=== Try $i of $Tries ==="
        & $Python $Eval --label $Label --precision $Precision --expect-step $Step --episodes $Episodes --headless
        if (Test-Path $Marker) { Write-Host "All episodes done for $Label."; exit 0 }
        Start-Sleep -Seconds 10
    }
    Write-Host "Stopped after $Tries tries without finishing. Read the messages above."
    exit 1
}
finally {
    Pop-Location
}
