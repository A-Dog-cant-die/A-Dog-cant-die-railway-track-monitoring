param([switch]$Execute)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath('D:\RAILWAY')
$manifestPath = Join-Path $projectRoot 'docs\experiment_history\release_assets_20261016.csv'
$rows = Import-Csv -LiteralPath $manifestPath
if ($rows.Count -ne 25) { throw "Expected 25 release assets, found $($rows.Count)" }
$verifyScript = Join-Path $projectRoot 'docs\experiment_history\verify_release_remote.py'
& python $verifyScript
if ($LASTEXITCODE -ne 0) { throw 'Remote release verification failed' }
$localHead = (& git -C $projectRoot rev-parse HEAD).Trim()
$remoteHead = ((& git -C $projectRoot ls-remote origin refs/heads/main) -split '\s+')[0]
if ($localHead -ne $remoteHead) { throw 'Local cleanup ledger has not been pushed to GitHub main' }

function Assert-ProjectPath([string]$candidate) {
    $full = [IO.Path]::GetFullPath($candidate)
    $prefix = $projectRoot.TrimEnd('\') + '\'
    if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path outside railway project: $full"
    }
    if (-not (Test-Path -LiteralPath $full)) { throw "Missing cleanup target: $full" }
    $item = Get-Item -LiteralPath $full -Force
    if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing reparse point: $full"
    }
    return $full
}

$approvedFiles = @()
$trackedFiles = @()
foreach ($row in $rows) {
    if (-not $row.remote_asset_id -or $row.remote_digest -ne ('sha256:' + $row.sha256)) {
        throw "Unverified release asset: $($row.source_path)"
    }
    $candidate = Join-Path $projectRoot ($row.source_path.Replace('/', '\'))
    $path = Assert-ProjectPath $candidate
    if ((Get-Item -LiteralPath $path).PSIsContainer) { throw "Expected file: $path" }
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $row.sha256) { throw "Local hash changed: $path" }
    $trackedEntry = & git -C $projectRoot ls-files --stage -- $row.source_path
    if ($trackedEntry) { $trackedFiles += $path } else { $approvedFiles += $path }
}

# These three trees were compared file-by-file against existing ZIP members
# by filename, byte count and CRC32. The v4 tree's two extra JSON files were
# copied to docs/experiment_history/v4_unpacked_delta and pushed separately.
$duplicateDirectories = @(
    'D:\RAILWAY\latest_pf_frequency_control_20261015',
    'D:\RAILWAY\latest_regional_generalization_20261015_v2',
    'D:\RAILWAY\docs\rail_v4_review_20261014'
)
$approvedDirectories = @()
foreach ($candidate in $duplicateDirectories) {
    $path = Assert-ProjectPath $candidate
    if (-not (Get-Item -LiteralPath $path).PSIsContainer) { throw "Expected directory: $path" }
    $links = Get-ChildItem -LiteralPath $path -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue
    if ($links) { throw "Directory contains reparse points: $path" }
    $approvedDirectories += $path
}

# The Python environment is recreated from the tracked scripts and package
# requirements; it is not an experimental observation or source dataset.
$environmentPath = Assert-ProjectPath 'D:\RAILWAY\local_training_20261015\.venv'
$environmentLinks = Get-ChildItem -LiteralPath $environmentPath -Recurse -Force -Attributes ReparsePoint -ErrorAction SilentlyContinue
if ($environmentLinks) { throw "Environment contains reparse points: $environmentPath" }
$temporaryDirectories = @()
foreach ($directory in (Get-ChildItem -LiteralPath $projectRoot -Directory -Filter 'release_part_*')) {
    $path = Assert-ProjectPath $directory.FullName
    $children = @(Get-ChildItem -LiteralPath $path -Force)
    if ($children.Count -ne 1 -or $children[0].Name -ne 'part.bin' -or $children[0].PSIsContainer) {
        throw "Unexpected temporary directory contents: $path"
    }
    $temporaryDirectories += $path
}
$emptyDeliveryDirectory = 'D:\RAILWAY\DELIVERABLE_REGION5_SCREENING_20261011.zip'
if (Test-Path -LiteralPath $emptyDeliveryDirectory) {
    $path = Assert-ProjectPath $emptyDeliveryDirectory
    if (@(Get-ChildItem -LiteralPath $path -Force).Count -ne 0) { throw "Delivery directory is not empty: $path" }
    $temporaryDirectories += $path
}

foreach ($path in $approvedFiles) {
    if ($Execute) { Remove-Item -LiteralPath $path -Force }
    Write-Output "$(if ($Execute) {'DELETED'} else {'READY'}) $path"
}
foreach ($path in $trackedFiles) { Write-Output "KEPT_TRACKED $path" }
foreach ($path in $approvedDirectories + @($environmentPath) + $temporaryDirectories) {
    if ($Execute) { Remove-Item -LiteralPath $path -Recurse -Force }
    Write-Output "$(if ($Execute) {'DELETED'} else {'READY'}) $path"
}
