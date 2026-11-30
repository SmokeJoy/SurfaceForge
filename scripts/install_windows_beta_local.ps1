<#
.SYNOPSIS
    Install the locally built SurfaceForge Studio Beta bundle into %LOCALAPPDATA%\Programs\SurfaceForgeStudio
    and create Start Menu / Desktop shortcuts launching without a terminal window.
#>
[CmdletBinding()]
param(
    [string]$InstallDir = $(Join-Path $env:LOCALAPPDATA "Programs\SurfaceForgeStudio"),
    [switch]$CreateDesktopShortcut
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SourceBundle = Join-Path $RepoRoot "dist\SurfaceForgeStudio"
$SourceExe = Join-Path $SourceBundle "SurfaceForgeStudio.exe"

if (-not (Test-Path $SourceExe)) {
    throw "Built bundle not found at $SourceBundle. Run scripts/build_windows_beta.ps1 first."
}

if (Test-Path $InstallDir) {
    Remove-Item -Path $InstallDir -Recurse -Force
}
New-Item -Path $InstallDir -ItemType Directory -Force | Out-Null
Copy-Item -Path (Join-Path $SourceBundle "*") -Destination $InstallDir -Recurse -Force

$InstalledExe = Join-Path $InstallDir "SurfaceForgeStudio.exe"
if (-not (Test-Path $InstalledExe)) {
    throw "Installed executable missing at $InstalledExe"
}

$WshShell = New-Object -ComObject WScript.Shell
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) "SurfaceForge Studio"
New-Item -Path $StartMenuDir -ItemType Directory -Force | Out-Null

$MenuLnk = $WshShell.CreateShortcut((Join-Path $StartMenuDir "SurfaceForge Studio.lnk"))
$MenuLnk.TargetPath = $InstalledExe
$MenuLnk.WorkingDirectory = $InstallDir
$MenuLnk.IconLocation = "$InstalledExe,0"
$MenuLnk.Description = "SurfaceForge Studio Beta Candidate"
$MenuLnk.Save()

if ($CreateDesktopShortcut) {
    $DesktopDir = [Environment]::GetFolderPath("Desktop")
    $DeskLnk = $WshShell.CreateShortcut((Join-Path $DesktopDir "SurfaceForge Studio.lnk"))
    $DeskLnk.TargetPath = $InstalledExe
    $DeskLnk.WorkingDirectory = $InstallDir
    $DeskLnk.IconLocation = "$InstalledExe,0"
    $DeskLnk.Description = "SurfaceForge Studio Beta Candidate"
    $DeskLnk.Save()
}

Write-Host "[SurfaceForge Local Install] Installed to: $InstallDir"
Write-Host "[SurfaceForge Local Install] Start Menu shortcut created in: $StartMenuDir"
