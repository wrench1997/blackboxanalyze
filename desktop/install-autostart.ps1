# Register the installer download server to start at logon.
#
# Uses a shortcut in the current user's Startup folder rather than a Windows
# service: a service needs administrator rights, and this endpoint only needs to
# read one directory and answer HTTP on the LAN.
#
# Run:  powershell -ExecutionPolicy Bypass -File install-autostart.ps1
# Undo: powershell -ExecutionPolicy Bypass -File install-autostart.ps1 -Uninstall

param(
  [switch]$Uninstall,
  [int]$Port = 8920,
  [string]$Root = ''
)

$ErrorActionPreference = 'Stop'

$desktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$serverScript = Join-Path $desktopDir 'download-server.cjs'
$repoRoot = Split-Path -Parent $desktopDir
if (-not $Root) { $Root = Join-Path $repoRoot 'release' }

$startupDir = [Environment]::GetFolderPath('Startup')
$shortcutPath = Join-Path $startupDir 'BBA Installer Download.lnk'

if ($Uninstall) {
  if (Test-Path $shortcutPath) {
    Remove-Item $shortcutPath -Force
    Write-Host "Removed startup shortcut: $shortcutPath"
  } else {
    Write-Host "No startup shortcut found at $shortcutPath"
  }
  # Stop a running copy so the change is visible immediately.
  Get-CimInstance Win32_Process |
    Where-Object { $_.CommandLine -like '*download-server.cjs*' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Write-Host 'Stopped any running download server.'
  return
}

if (-not (Test-Path $serverScript)) { throw "download-server.cjs not found at $serverScript" }
if (-not (Test-Path $Root)) { throw "installer directory not found at $Root" }

$node = (Get-Command node -ErrorAction SilentlyContinue).Source
if (-not $node) { throw 'node.exe not found on PATH; install Node.js or fix PATH first.' }

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $node
$shortcut.Arguments = "`"$serverScript`" `"$Root`" $Port 0.0.0.0"
$shortcut.WorkingDirectory = $desktopDir
$shortcut.WindowStyle = 7          # minimized: it is a background service
$shortcut.Description = "Serves the managed-edition installer on port $Port"
$shortcut.Save()

Write-Host "Startup shortcut created: $shortcutPath"
Write-Host "  target : $node"
Write-Host "  args   : `"$serverScript`" `"$Root`" $Port 0.0.0.0"
Write-Host ''
Write-Host 'It starts at next logon. To start it now without logging out:'
Write-Host "  Start-Process -FilePath '$node' -ArgumentList '`"$serverScript`"','`"$Root`"','$Port','0.0.0.0' -WindowStyle Hidden"
