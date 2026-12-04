# Opens the tinymoe lab with a working Run tab (start, retry and stop benchmarks from the page).
#   .\run_ui.ps1            # then use the Run tab in the browser window that opens
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
if (-not $py) { throw "Python was not found. Install Python 3.10+ from python.org and tick 'Add to PATH'." }
& $py.Source -m tinymoe.bench serve @args
