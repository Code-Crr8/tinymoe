# Run the tinymoe benchmark suite against a model served by Ollama (or any OpenAI-style server).
#
#   .\run_benchmarks.ps1 -Model <name-in-ollama>
#   .\run_benchmarks.ps1 -Model <name> -Limit 10          # quick check first
#   .\run_benchmarks.ps1 -Model <name> -Only translate reasoning
#   .\run_benchmarks.ps1 -Model <name> -Chat              # instruct models: let the server apply the chat template
#   .\run_benchmarks.ps1 -Model local -Backend openai -HostUrl http://127.0.0.1:8080/v1 -RunId mymodel
#
# See docs\USING_THE_BENCHMARK.md. Needs Python 3.10 or newer; nothing to pip install.
param(
  [Parameter(Mandatory = $true)][string]$Model,
  [ValidateSet("ollama", "openai")][string]$Backend = "ollama",
  [ValidateSet("small", "full")][string]$Scale = "small",
  [string[]]$Only,
  [int]$Limit = 0,
  [switch]$Chat,
  [string]$HostUrl,
  [string]$RunId
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command py -ErrorAction SilentlyContinue }
if (-not $py) { throw "Python was not found. Install Python 3.10+ from python.org and tick 'Add to PATH'." }
$argv = @("-m", "tinymoe.bench", "suite", "--model", $Model, "--backend", $Backend, "--scale", $Scale)
if ($Only) { $argv += "--only"; $argv += $Only }
if ($Limit -gt 0) { $argv += "--limit"; $argv += "$Limit" }
if ($Chat) { $argv += "--chat" }
if ($RunId) { $argv += "--run-id"; $argv += $RunId }
if ($HostUrl) { $argv += "--host"; $argv += $HostUrl }
& $py.Source @argv
exit $LASTEXITCODE
