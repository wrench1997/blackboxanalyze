# Release the managed edition to the LAN update feed.
#
# One command does the whole loop: build the NSIS installer, deploy the three
# files electron-updater needs, verify the manifest hash matches the payload,
# then raise min_client_version on the control server so old clients are told
# to upgrade.
#
#   powershell -ExecutionPolicy Bypass -File release-managed.ps1 -Version 0.1.16
#   powershell -ExecutionPolicy Bypass -File release-managed.ps1 -SkipBuild   # redeploy only
#   powershell -ExecutionPolicy Bypass -File release-managed.ps1 -SkipBuild -SkipPolicy
#
# Why each step exists (learned the hard way on 0.1.15):
#   - compression level 1: NSIS default took >9 min on a 382 MB payload and had
#     to be killed; level 1 finishes in about that same time but predictably.
#   - file names must match latest.yml exactly. Deploying a renamed exe gives a
#     404 at download time, and electron-updater only reports it as a generic
#     failure long after the fact.
#   - the sha512 in latest.yml must equal the deployed file's sha512, or the
#     client downloads the whole thing and then refuses to install it.

param(
  [string]$Version = '',
  [switch]$SkipBuild,
  [switch]$SkipPolicy,
  [string]$AdminPassword = $env:BBA_ADMIN_PASSWORD,
  [string]$ControlUrl = 'http://127.0.0.1:8900',
  [string]$FeedBaseUrl = 'http://192.168.166.8:8920',
  [string]$ReleaseDir = '',
  [string]$DesktopDir = ''
)

$ErrorActionPreference = 'Stop'

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $DesktopDir) { $DesktopDir = $scriptDir }
$repoRoot = Split-Path -Parent $DesktopDir
if (-not $ReleaseDir) { $ReleaseDir = Join-Path $repoRoot 'release' }

$pkgPath = Join-Path $DesktopDir 'package.json'
$distDir = Join-Path $DesktopDir 'dist\managed'

function Write-Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }
function Write-Ok($text)   { Write-Host "  OK   $text" -ForegroundColor Green }
function Write-Warn2($text){ Write-Host "  WARN $text" -ForegroundColor Yellow }
function Fail($text)       { Write-Host "  FAIL $text" -ForegroundColor Red; exit 1 }

# ---------- 1. version ----------
Write-Step 'Version'
$pkg = Get-Content $pkgPath -Raw | ConvertFrom-Json
$currentVersion = $pkg.version
if (-not $Version) {
  $Version = $currentVersion
  Write-Ok "using package.json version $Version (pass -Version to bump)"
} else {
  if ($Version -notmatch '^\d+\.\d+\.\d+$') { Fail "version must look like 0.1.16, got '$Version'" }
  if ($Version -ne $currentVersion) {
    # Rewrite only the top-level version line so formatting and key order survive.
    $raw = Get-Content $pkgPath -Raw
    $raw = $raw -replace '("version"\s*:\s*")[^"]*(")', "`${1}$Version`${2}"
    Set-Content -Path $pkgPath -Value $raw -NoNewline -Encoding UTF8
    Write-Ok "package.json version $currentVersion -> $Version"
  } else {
    Write-Ok "package.json already at $Version"
  }
}

# ---------- 2. build ----------
if (-not $SkipBuild) {
  Write-Step "Build managed NSIS $Version"
  $running = Get-CimInstance Win32_Process |
    Where-Object { $_.ExecutablePath -like "$repoRoot\desktop\dist*" }
  if ($running) {
    Fail "a packaged app is running from dist\ and locks the output. Close it first (PIDs: $($running.ProcessId -join ', '))"
  }
  $env:ELECTRON_BUILDER_COMPRESSION_LEVEL = '1'
  Push-Location $DesktopDir
  try {
    & node (Join-Path $DesktopDir 'build-editions.cjs') --edition=managed --target=nsis
    if ($LASTEXITCODE -ne 0) { Fail "electron-builder exited $LASTEXITCODE" }
  } finally {
    Pop-Location
    Remove-Item Env:\ELECTRON_BUILDER_COMPRESSION_LEVEL -ErrorAction SilentlyContinue
  }
  Write-Ok 'build finished'
} else {
  Write-Step 'Build skipped (-SkipBuild)'
}

# ---------- 3. locate artifacts ----------
Write-Step 'Artifacts'
$manifest = Join-Path $distDir 'latest.yml'
if (-not (Test-Path $manifest)) { Fail "latest.yml not found at $manifest - run without -SkipBuild" }

# Parse the manifest rather than guessing names: the client downloads exactly
# what is written here, so this is the only correct source for the file name.
$manifestText = Get-Content $manifest -Raw
$urlMatch = [regex]::Match($manifestText, '(?m)^\s*-\s*url:\s*(.+?)\s*$')
if (-not $urlMatch.Success) { Fail 'latest.yml has no files[].url entry' }
$artifactName = $urlMatch.Groups[1].Value.Trim()
$shaMatch = [regex]::Match($manifestText, '(?m)^sha512:\s*(.+?)\s*$')
if (-not $shaMatch.Success) { Fail 'latest.yml has no sha512 entry' }
$expectedSha = $shaMatch.Groups[1].Value.Trim()
$manifestVersion = ([regex]::Match($manifestText, '(?m)^version:\s*(.+?)\s*$')).Groups[1].Value.Trim()

$artifactPath = Join-Path $distDir $artifactName
$blockmapPath = "$artifactPath.blockmap"
foreach ($p in @($artifactPath, $blockmapPath)) {
  if (-not (Test-Path $p)) { Fail "missing artifact: $p" }
}
Write-Ok "artifact  $artifactName"
Write-Ok "manifest version $manifestVersion"

if ($manifestVersion -ne $Version) {
  Fail "manifest says $manifestVersion but this release is $Version - the build did not pick up the version bump"
}

# ---------- 4. deploy ----------
Write-Step "Deploy to $ReleaseDir"
New-Item -ItemType Directory -Path $ReleaseDir -Force | Out-Null

# Clear stale installers so an old version cannot be served by name.
Get-ChildItem $ReleaseDir -Filter '*.exe' -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem $ReleaseDir -Filter '*.blockmap' -ErrorAction SilentlyContinue | Remove-Item -Force

Copy-Item $artifactPath (Join-Path $ReleaseDir $artifactName) -Force
Copy-Item $blockmapPath (Join-Path $ReleaseDir "$artifactName.blockmap") -Force
Copy-Item $manifest (Join-Path $ReleaseDir 'latest.yml') -Force
Write-Ok "deployed $artifactName + blockmap + latest.yml"

# ---------- 5. verify the hash ----------
Write-Step 'Verify sha512'
$deployed = Join-Path $ReleaseDir $artifactName
$actualSha = [Convert]::ToBase64String(
  [System.Security.Cryptography.SHA512]::Create().ComputeHash(
    [System.IO.File]::ReadAllBytes($deployed)))
if ($actualSha -ne $expectedSha) {
  Fail "sha512 mismatch. manifest=$expectedSha deployed=$actualSha"
}
$sizeMb = [math]::Round((Get-Item $deployed).Length / 1MB, 2)
Write-Ok "sha512 matches ($sizeMb MB)"

# ---------- 6. verify the feed over HTTP ----------
Write-Step "Verify feed at $FeedBaseUrl"
try {
  $health = Invoke-RestMethod -Uri "$FeedBaseUrl/health" -TimeoutSec 10
  if (-not ($health.files -contains $artifactName)) {
    Fail "download server does not list $artifactName (it may be serving a different directory)"
  }
  Write-Ok 'health lists the artifact'
} catch {
  Write-Warn2 "download server unreachable at $FeedBaseUrl - deploy is on disk but not being served"
}

foreach ($probe in @('latest.yml', $artifactName)) {
  try {
    $r = Invoke-WebRequest -Uri "$FeedBaseUrl/$probe" -Method Head -TimeoutSec 20 -UseBasicParsing
    Write-Ok "HEAD $probe -> $($r.StatusCode)"
  } catch {
    Write-Warn2 "HEAD $probe failed: $($_.Exception.Message)"
  }
}

# ---------- 7. raise the version gate ----------
if ($SkipPolicy) {
  Write-Step 'Policy skipped (-SkipPolicy)'
} else {
  Write-Step "Raise min_client_version to $Version"
  if (-not $AdminPassword) {
    $secure = Read-Host "Admin password for $ControlUrl" -AsSecureString
    $AdminPassword = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
      [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure))
  }
  try {
    $loginBody = @{ username = 'admin'; password = $AdminPassword; scope = 'admin' } | ConvertTo-Json -Compress
    $login = Invoke-RestMethod -Uri "$ControlUrl/api/auth/login" -Method Post `
      -ContentType 'application/json' -Body $loginBody -TimeoutSec 15
    if (-not $login.ok) { Fail "login rejected: $($login.message)" }
    $headers = @{ Authorization = "Bearer $($login.token)" }
    $policyBody = @{ min_client_version = $Version } | ConvertTo-Json -Compress
    $updated = Invoke-RestMethod -Uri "$ControlUrl/api/admin/policy" -Method Put `
      -Headers $headers -ContentType 'application/json' -Body $policyBody -TimeoutSec 15
    if (-not $updated.ok) { Fail "policy update rejected: $($updated.message)" }
    Write-Ok "min_client_version = $($updated.policy.min_client_version)"
  } catch {
    Write-Warn2 "policy update failed: $($_.Exception.Message)"
    Write-Warn2 "clients will not be told to upgrade until this is set in the admin console"
  }
}

# ---------- summary ----------
Write-Step 'Done'
Write-Host "  version : $Version"
Write-Host "  feed    : $FeedBaseUrl"
Write-Host "  payload : $deployed ($sizeMb MB)"
Write-Host ''
Write-Host '  Clients check 60s after launch, then every 6h; install happens on quit.' -ForegroundColor DarkGray
Write-Host '  Old clients are gated at next login, not kicked mid-session.' -ForegroundColor DarkGray
