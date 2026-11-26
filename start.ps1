$ErrorActionPreference = "Continue"

# 1. 确保通往远端 A800 (GPU 4-7 DeepSeek-V4-Flash-0731) 的本地 SSH 隧道 (127.0.0.1:18001 -> 127.0.0.1:8001) 已启动
$tunnelListening = Get-NetTCPConnection -LocalPort 18001 -State Listen -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalAddress -in @("127.0.0.1", "::1") }
if (-not $tunnelListening) {
    Write-Host "🔌 正在启动远端 A800 (GPU 4-7) DeepSeek-V4-Flash-0731 SSH 本地隧道 (127.0.0.1:18001 -> 127.0.0.1:8001)..." -ForegroundColor Cyan
    # Use the `a800` SSH alias: it already carries Port 60228, User jirongtech and
    # IdentityFile ~/.ssh/id_ed25519_a800.  A bare "jirongtech@host" has no identity and
    # fails with "Permission denied (publickey,password)" (measured 2026-11-03).
    $tunnelProcess = Start-Process -FilePath "ssh" -ArgumentList "-o BatchMode=yes -o ExitOnForwardFailure=yes -o ConnectTimeout=15 -N -L 18001:127.0.0.1:8001 a800" -WindowStyle Hidden -PassThru
    $deadline = (Get-Date).AddSeconds(10)
    do {
        Start-Sleep -Milliseconds 500
        $tunnelProcess.Refresh()
        $tunnelListening = Get-NetTCPConnection -LocalPort 18001 -State Listen -ErrorAction SilentlyContinue |
            Where-Object { $_.LocalAddress -in @("127.0.0.1", "::1") }
    } while (-not $tunnelListening -and -not $tunnelProcess.HasExited -and (Get-Date) -lt $deadline)
    if (-not $tunnelListening) {
        Write-Error "DeepSeek SSH tunnel did not open 127.0.0.1:18001. Check SSH credentials and the pinned host key; no alternate endpoint is used."
        exit 1
    }
} else {
    Write-Host "✅ DeepSeek-V4-Flash-0731 SSH 隧道 (127.0.0.1:18001) 已在线" -ForegroundColor Green
}

# 2. 启动 Chrome 插件本地专用 AI 桥接与多步链式利用服务 (http://127.0.0.1:8861)
try {
    $modelList = Invoke-RestMethod -Uri "http://127.0.0.1:18001/v1/models" -Method Get -TimeoutSec 8
    $modelIds = @($modelList.data | ForEach-Object { $_.id })
    if (-not ($modelIds | Where-Object { $_ -match "DeepSeek-V4-Flash-0731" })) {
        throw "configured DeepSeek model identity not returned"
    }
} catch {
    Write-Error "DeepSeek tunnel preflight failed or returned a different model. The local bridge was not started."
    exit 1
}

$pyExe = "D:\Anaconda3\python.exe"
if (-not (Test-Path $pyExe)) {
    $pyExe = "python"
}

$bridgeListeners = @(Get-NetTCPConnection -LocalPort 8861 -State Listen -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalAddress -in @("127.0.0.1", "::1") })
if ($bridgeListeners.Count -gt 0) {
    $bridgePids = @($bridgeListeners | Select-Object -ExpandProperty OwningProcess -Unique)
    if ($bridgePids.Count -ne 1) {
        Write-Error "Multiple processes own the local bridge port 8861; preserving them and refusing to start another bridge."
        exit 1
    }
    $bridgeProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$($bridgePids[0])" -ErrorAction SilentlyContinue
    if (-not $bridgeProcess -or $bridgeProcess.CommandLine -notmatch '(^|\s)-m\s+app\.local_server(\s|$)') {
        Write-Error "Port 8861 is occupied by an unrecognized process; preserving it and refusing to start another bridge."
        exit 1
    }
    try {
        $bridgeHealth = Invoke-RestMethod -Uri "http://127.0.0.1:8861/health" -Method Get -TimeoutSec 5
        if ($bridgeHealth.service -ne "BlackBoxAnalyze Local AI Formal Verification & Multi-Step Exploit Chain Engine") {
            throw "Local bridge identity mismatch"
        }
        Write-Host "✅ Existing verified local bridge (PID $($bridgePids[0])) will be reused." -ForegroundColor Green
    } catch {
        Write-Error "The existing app.local_server process did not pass the local identity check; preserving it."
        exit 1
    }
} else {
    Write-Host "🚀 正在启动 Chrome 插件本地双脑桥接服务 (http://127.0.0.1:8861)..." -ForegroundColor Cyan
    & $pyExe -m app.local_server
}
