param([Parameter(Mandatory=$true)][string]$ManifestSha256,[switch]$ApproveLocalStart)
$ErrorActionPreference='Stop'
if(!$ApproveLocalStart){throw 'Use -ApproveLocalStart for this foreground localhost session'}
if($ManifestSha256 -notmatch '^[a-fA-F0-9]{64}$' -or (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'PACKAGE_MANIFEST.json') -Algorithm SHA256).Hash -ne $ManifestSha256){throw 'Reviewed manifest differs; STOP'}
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if(!(Test-Path -LiteralPath $python)){throw 'Run offline Setup-Laptop.ps1 and Check-Laptop.ps1 first'}
Write-Host 'Verity: http://127.0.0.1:8104/ ; keep this window open. Ctrl+C stops this foreground server.'
& $python -E -s -B (Join-Path $PSScriptRoot 'portable_demo.py') --port 8104 --approve-local-start
if($LASTEXITCODE -ne 0){throw 'Server stopped with an error; preserve it. No automatic restart.'}
