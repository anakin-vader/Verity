param([Parameter(Mandatory=$true)][string]$ManifestSha256)
$ErrorActionPreference='Stop'
if($ManifestSha256 -notmatch '^[a-fA-F0-9]{64}$' -or (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot 'PACKAGE_MANIFEST.json') -Algorithm SHA256).Hash -ne $ManifestSha256){throw 'Manifest hash differs; STOP'}
$python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if(!(Test-Path -LiteralPath $python)){throw 'Run Setup-Laptop.ps1 first'}
& $python -E -s -B -m pip check
if($LASTEXITCODE -ne 0){throw 'Dependency consistency failed'}
& $python -E -s -B (Join-Path $PSScriptRoot 'qualify_laptop.py')
if($LASTEXITCODE -ne 0){throw 'Qualification failed; keep evidence. Do not bypass checks or retry automatically.'}
