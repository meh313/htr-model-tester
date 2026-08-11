[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 7860
)

$ErrorActionPreference = 'Stop'
$Distro = 'Ubuntu'
$WindowsProject = 'D:\work\Infoscribe\HTR\HTR Model Tester'
$WslProject = '/mnt/d/work/Infoscribe/HTR/HTR Model Tester'
$WslModels = '/mnt/d/work/Infoscribe/HTR/Models'
$Venv = '/home/mehdi/.venvs/kraken-italian-v6'

if (-not (Test-Path -LiteralPath (Join-Path $WindowsProject 'app.py'))) {
    throw "HTR Model Tester was not found at $WindowsProject"
}

$bash = @"
set -euo pipefail
source '$Venv/bin/activate'
export HTR_MODEL_ROOT='$WslModels'
export HTR_TESTER_PORT='$Port'
cd '$WslProject'
exec python app.py
"@

$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($bash))
Write-Host "Starting HTR Model Tester at http://127.0.0.1:$Port"
Write-Host 'Press Ctrl+C in this window to stop it.'
& wsl.exe -d $Distro -- bash -lc "echo $encoded | base64 -d | bash"
if ($LASTEXITCODE -ne 0) {
    throw "HTR Model Tester stopped with exit code $LASTEXITCODE."
}
