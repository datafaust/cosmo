# scripts/dev_run_windows_services.ps1
# Launch Cosmo Windows-side microservices in separate PowerShell windows.
# - cosmo-tts-piper : 9100
# - cosmo-llm-server: 8000
# - cosmo-faces     : 8008 (workers=1)
#
# Assumes each service has its own venv at:
#   services/<service>/.venv/Scripts/python.exe
#
# Run:
#   powershell -ExecutionPolicy Bypass -File .\scripts\dev_run_windows_services.ps1

$ErrorActionPreference = "Stop"

function Resolve-RepoRoot {
    # Preferred: $PSScriptRoot is reliable for scripts
    if ($PSScriptRoot -and (Test-Path $PSScriptRoot)) {
        return (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    }

    # Fallback: derive from invocation if available
    if ($MyInvocation -and $MyInvocation.MyCommand -and $MyInvocation.MyCommand.Path) {
        $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
        return (Resolve-Path (Join-Path $scriptDir "..")).Path
    }

    # Last fallback: assume current directory is repo root
    return (Get-Location).Path
}


function Start-UvicornService {
    param(
        [Parameter(Mandatory=$true)][string]$Name,
        [Parameter(Mandatory=$true)][string]$ServiceDir,
        [Parameter(Mandatory=$true)][int]$Port,
        [int]$Workers = 1,
        [string[]]$ExtraArgs = @()
    )

    if (-not (Test-Path $ServiceDir)) {
        Write-Host "[ERROR] Service directory not found: $ServiceDir" -ForegroundColor Red
        return
    }

    $serverPy = Join-Path $ServiceDir "server.py"
    if (-not (Test-Path $serverPy)) {
        Write-Host "[ERROR] server.py not found in: $ServiceDir" -ForegroundColor Red
        return
    }

    $venvPython = Join-Path $ServiceDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        Write-Host "[WARN] venv python not found at: $venvPython" -ForegroundColor Yellow
        Write-Host "       Falling back to 'python' on PATH for $Name" -ForegroundColor Yellow
        $venvPython = "python"
    }

    # Build uvicorn args
    $uvicornArgs = @(
        "-m", "uvicorn", "server:app",
        "--host", "0.0.0.0",
        "--port", "$Port"
    )

    if ($Workers -gt 1) {
        $uvicornArgs += @("--workers", "$Workers")
    } elseif ($Workers -eq 1 -and ($Name -match "faces")) {
        # You asked explicitly for faces workers=1; uvicorn default is 1 anyway.
        $uvicornArgs += @("--workers", "1")
    }

    if ($ExtraArgs.Count -gt 0) {
        $uvicornArgs += $ExtraArgs
    }

    $argString = $uvicornArgs -join " "

    Write-Host "[START] $Name" -ForegroundColor Cyan
    Write-Host "        dir : $ServiceDir"
    Write-Host "        cmd : $venvPython $argString"

    # Launch in a new PowerShell window so logs are visible per service
    Start-Process -FilePath "powershell.exe" `
        -WorkingDirectory $ServiceDir `
        -ArgumentList @(
            "-NoExit",
            "-Command",
            "& `"$venvPython`" $argString"
        ) | Out-Null
}

# --------------------------
# Main
# --------------------------
$repoRoot = Resolve-RepoRoot
Write-Host "[dev] Repo root: $repoRoot" -ForegroundColor Green

# Update these folder names if your service folders differ
$ttsDir   = Join-Path $repoRoot "services\cosmo-tts-piper"
$llmDir   = Join-Path $repoRoot "services\cosmo-llm-server"
$facesDir = Join-Path $repoRoot "services\cosmo-faces-server"

Start-UvicornService -Name "cosmo-tts-piper"  -ServiceDir $ttsDir   -Port 9100
Start-UvicornService -Name "cosmo-llm-server" -ServiceDir $llmDir   -Port 8000
Start-UvicornService -Name "cosmo-faces"      -ServiceDir $facesDir -Port 8008 -Workers 1

Write-Host "[dev] Launched services. Close each window or Ctrl+C inside each to stop." -ForegroundColor Green
