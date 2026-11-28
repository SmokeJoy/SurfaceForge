# Crea collegamento Desktop per NoLimits3D SurfaceForge Studio v0.2 Alpha
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Desktop = [Environment]::GetFolderPath("Desktop")
$Wsh = New-Object -ComObject WScript.Shell
$Sc = $Wsh.CreateShortcut((Join-Path $Desktop "SurfaceForge Studio v0.2 Alpha.lnk"))
$Sc.TargetPath = Join-Path $Root "scripts\launch_studio.bat"
$Sc.WorkingDirectory = $Root
$Sc.IconLocation = Join-Path $Root "desktop\assets\surfaceforge_icon.ico"
$Sc.Description = "NoLimits3D SurfaceForge Studio v0.2 Alpha"
$Sc.Save()
Write-Host "Collegamento creato su Desktop:" $Sc.FullName
