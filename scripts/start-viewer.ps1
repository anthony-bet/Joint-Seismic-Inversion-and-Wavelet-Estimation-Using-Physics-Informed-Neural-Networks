# Execute from PowerShell: .\scripts\start-viewer.ps1
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot 'src'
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
    throw 'Conda não encontrado. Execute pelo Anaconda Prompt: conda run -n torch python -m seismic_inversion.viewer, com PYTHONPATH=src.'
}
Push-Location $projectRoot
try {
    $env:PYTHONPATH = $sourceRoot
    & $condaExecutable run --no-capture-output -n torch python -m seismic_inversion.viewer
    if ($LASTEXITCODE -ne 0) { throw "A interface terminou com código $LASTEXITCODE." }
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
