$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$vendorDir = Join-Path $PSScriptRoot 'vendor'
New-Item -ItemType Directory -Force -Path $vendorDir | Out-Null

$proxy = $env:HTTPS_PROXY
if (-not $proxy) { $proxy = $env:HTTP_PROXY }
if (-not $proxy) {
  $clash = Get-NetTCPConnection -State Listen -LocalPort 7897 -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($clash) {
    $proxy = 'http://127.0.0.1:7897'
  }
}

$assets = @(
  @{
    Name = 'httpx_1.13.1_linux_amd64.zip'
    Url  = 'https://github.com/projectdiscovery/httpx/releases/download/v1.13.1/httpx_1.13.1_linux_amd64.zip'
  },
  @{
    Name = 'nuclei_3.11.1_linux_amd64.zip'
    Url  = 'https://github.com/projectdiscovery/nuclei/releases/download/v3.11.1/nuclei_3.11.1_linux_amd64.zip'
  },
  @{
    Name = 'trivy_0.77.0_Linux-64bit.tar.gz'
    Url  = 'https://github.com/aquasecurity/trivy/releases/download/v0.77.0/trivy_0.77.0_Linux-64bit.tar.gz'
  }
)

foreach ($asset in $assets) {
  $dest = Join-Path $vendorDir $asset.Name
  if ((Test-Path $dest) -and ((Get-Item $dest).Length -gt 1048576)) {
    Write-Host "[cached] $($asset.Name) ($((Get-Item $dest).Length) bytes)"
    continue
  }
  $tmp = "$dest.part"
  if (Test-Path $tmp) { Remove-Item -Force $tmp }
  Write-Host "[downloading] $($asset.Name)..."
  $curlArgs = @('-fSL', '--connect-timeout', '20', '--max-time', '300')
  if ($proxy) {
    Write-Host "  using proxy $proxy"
    $curlArgs += @('-x', $proxy)
  }
  $curlArgs += @('-o', $tmp, $asset.Url)
  & curl.exe @curlArgs
  if ($LASTEXITCODE -ne 0) {
    throw "Failed to download $($asset.Url) (exit $LASTEXITCODE)"
  }
  Move-Item -Force $tmp $dest
  Write-Host "[ready] $($asset.Name) ($((Get-Item $dest).Length) bytes)"
}

Push-Location $repoRoot
try {
  Write-Host "[docker] building and starting bba-probe-worker..."
  & docker compose -f docker-compose.probe.yml up -d --build
  if ($LASTEXITCODE -ne 0) {
    throw "docker compose up failed (exit $LASTEXITCODE)"
  }
} finally {
  Pop-Location
}
