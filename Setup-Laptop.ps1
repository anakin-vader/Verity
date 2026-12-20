param([string]$PythonExe,[string]$Wheelhouse,[Parameter(Mandatory=$true)][string]$ManifestSha256)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
if(!$Wheelhouse){$Wheelhouse=Join-Path $root 'wheelhouse'}
if(!(Test-Path -LiteralPath $Wheelhouse -PathType Container)){throw 'Provide the trusted local wheelhouse before setup'}
if($ManifestSha256 -notmatch '^[a-fA-F0-9]{64}$' -or (Get-FileHash -LiteralPath (Join-Path $root 'PACKAGE_MANIFEST.json') -Algorithm SHA256).Hash -ne $ManifestSha256){throw 'Reviewed package manifest hash differs; STOP'}
if(Test-Path -LiteralPath (Join-Path $root '.venv')){throw 'Environment already exists. Use Check-Laptop.ps1; no overwrite or automatic repair.'}
if(!$PythonExe){
 $launcher=Get-Command py.exe -ErrorAction SilentlyContinue
 if(!$launcher){throw 'Install official Python 3.12.10 x64, then specify -PythonExe'}
 $PythonExe=(& $launcher.Source -3.12 -c 'import sys;print(sys.executable)')
 if($LASTEXITCODE -ne 0){throw 'Python3.12 launcher failed'}
}
$PythonExe=[IO.Path]::GetFullPath($PythonExe)
if([IO.Path]::GetFileName($PythonExe) -cne 'python.exe'){throw 'Only python.exe permitted; pythonw.exe prohibited'}
if((Get-AuthenticodeSignature -LiteralPath $PythonExe).Status -ne 'Valid'){throw 'Python executable signature must be valid; STOP'}
& $PythonExe -E -s -B -c 'import sys,struct;assert sys.version_info[:3]==(3,12,10) and struct.calcsize("P")==8,"Python 3.12.10 x64 required"'
if($LASTEXITCODE -ne 0){throw 'Unsupported Python'}
& $PythonExe -E -s -B (Join-Path $root 'verify_package.py')
if($LASTEXITCODE -ne 0){throw 'Package integrity failed'}
& $PythonExe -E -s -B -m venv (Join-Path $root '.venv')
if($LASTEXITCODE -ne 0){throw 'Environment creation failed; preserve diagnostics; no retry'}
$python=Join-Path $root '.venv\Scripts\python.exe'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PIP_CONFIG_FILE='NUL'
# Bootstrap pip from exactly one hash-bound official wheel before installing the graph.
& $python -E -s -B -m pip --isolated install --no-index --find-links $Wheelhouse --no-deps --only-binary=:all: --require-hashes --no-cache-dir -r (Join-Path $root 'requirements-bootstrap.lock')
if($LASTEXITCODE -ne 0){throw 'Verified pip bootstrap failed; partial environment retained.'}
& $python -E -s -B -m pip --isolated install --no-index --find-links $Wheelhouse --only-binary=:all: --require-hashes --no-cache-dir -r (Join-Path $root 'requirements-offline.lock')
if($LASTEXITCODE -ne 0){throw 'Offline installation failed; partial environment retained. No automatic repair.'}
& $python -E -s -B -m pip check
if($LASTEXITCODE -ne 0){throw 'Dependency consistency failed'}
Write-Host 'Offline setup complete. No server started. Run Check-Laptop.ps1 next.'
