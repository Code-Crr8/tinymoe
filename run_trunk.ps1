# Train the trunk (one session under an hour; run the same command again to resume).
#   .\run_trunk.ps1 -Prepare -Text data\text\train.txt -ValText data\text\valid.txt   # once: tokenizer + token files
#   .\run_trunk.ps1 -BenchOnly                                                       # measure speed, print the plan
#   .\run_trunk.ps1                                                                   # train (or resume)
param(
  [string]$Preset = "48m",
  [string]$Data = "data\trunk",
  [string]$Out = "runs\trunk48",
  [switch]$Prepare,
  [string[]]$Text,
  [string[]]$ValText,
  [switch]$BenchOnly,
  [switch]$Fresh
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { throw "Run .\setup.ps1 first." }
if ($Prepare) {
  & $vpy -m tinymoe.lm.prepare --text $Text --val-text $ValText --out $Data
  exit $LASTEXITCODE
}
$argv = @("-m", "tinymoe.lm.train", "--data", "$Data\train.bin", "--val", "$Data\val.bin", "--out", $Out, "--preset", $Preset)
if ($BenchOnly) { $argv += "--bench-only" }
if ($Fresh) { $argv += "--fresh" }
& $vpy @argv
exit $LASTEXITCODE
