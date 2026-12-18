# Execute from PowerShell: .\scripts\start-time-shift-demo.ps1
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$previousPythonPath = $env:PYTHONPATH
$condaCommand = Get-Command conda -ErrorAction SilentlyContinue
if ($condaCommand -and $condaCommand.CommandType -eq 'Application') {
    $condaExecutable = $condaCommand.Source
} elseif ($env:CONDA_EXE) {
    $condaExecutable = $env:CONDA_EXE
} else {
    $condaExecutable = Join-Path $env:USERPROFILE 'anaconda3\Scripts\conda.exe'
}
if (-not (Test-Path -LiteralPath $condaExecutable)) {
    throw 'Conda não encontrado. Use o ambiente torch com PYTHONPATH=src.'
}
Push-Location $projectRoot
try {
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    & $condaExecutable run --no-capture-output -n torch python -m seismic_inversion.time_shift_demo
    if ($LASTEXITCODE -ne 0) { throw "A aplicação terminou com código $LASTEXITCODE." }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
