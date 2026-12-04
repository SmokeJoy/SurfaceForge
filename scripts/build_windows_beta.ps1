<#
.SYNOPSIS
    Build SurfaceForge Studio Windows Beta Candidate (--onedir --windowed) via PyInstaller.
#>
[CmdletBinding()]
param(
    [switch]$SkipSync
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $RepoRoot

try {
    if (-not $SkipSync) {
        Write-Host "[SurfaceForge Beta Build] Syncing packaging dependencies via uv..."
        & uv sync --extra dev --extra packaging
        if ($LASTEXITCODE -ne 0) {
            throw "uv sync --extra dev --extra packaging failed with exit code $LASTEXITCODE"
        }
    }

    $PyInstallerExe = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"
    if (-not (Test-Path $PyInstallerExe)) {
        throw "PyInstaller executable not found at $PyInstallerExe. Run without -SkipSync first."
    }

    $MetaPath = Join-Path $RepoRoot "desktop\_build_meta.json"
    $GitShaFull = (& git rev-parse HEAD).Trim()
    $GitShaShort = (& git rev-parse --short HEAD).Trim()
    $BuildUtc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    $MetaJson = @{
        build_sha = $GitShaShort
        build_sha_full = $GitShaFull
        build_timestamp_utc = $BuildUtc
    } | ConvertTo-Json
    [System.IO.File]::WriteAllText($MetaPath, $MetaJson, (New-Object System.Text.UTF8Encoding($false)))

    $SpecPath = Join-Path $RepoRoot "packaging\surfaceforge_studio.spec"
    Write-Host "[SurfaceForge Beta Build] Running PyInstaller on $SpecPath (build_sha=$GitShaShort)..."
    & $PyInstallerExe --noconfirm --clean $SpecPath
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }

    $BundleDir = Join-Path $RepoRoot "dist\SurfaceForgeStudio"
    $TargetExe = Join-Path $BundleDir "SurfaceForgeStudio.exe"
    if (-not (Test-Path $TargetExe)) {
        throw "Expected executable not generated: $TargetExe"
    }

    $IsccCmd = Get-Command "iscc" -ErrorAction SilentlyContinue
    if ($IsccCmd) {
        Write-Host "[SurfaceForge Beta Build] Found Inno Setup CLI (iscc); building installer..."
        & $IsccCmd.Source (Join-Path $RepoRoot "packaging\surfaceforge_beta.iss")
        if ($LASTEXITCODE -ne 0) {
            throw "Inno Setup compiler failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host "[SurfaceForge Beta Build] Note: 'iscc' (Inno Setup 6) not on PATH; .iss installer skipped."
    }

    $Hash = (Get-FileHash -Path $TargetExe -Algorithm SHA256).Hash
    $FileCount = (Get-ChildItem -Path $BundleDir -Recurse -File).Count
    Write-Host "[SurfaceForge Beta Build] SUCCESS"
    Write-Host "  Bundle dir : $BundleDir"
    Write-Host "  Executable : $TargetExe"
    Write-Host "  Build SHA  : $GitShaShort ($GitShaFull)"
    Write-Host "  Files      : $FileCount"
    Write-Host "  SHA256     : $Hash"
} finally {
    if ($MetaPath -and (Test-Path $MetaPath)) {
        Remove-Item $MetaPath -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
