# Synchronize the published source repository to its dedicated Wenlab mirror.
[CmdletBinding()]
param([switch]$DryRun, [switch]$UseSsh443, [string]$HttpsProxy)

$ErrorActionPreference = 'Stop'
$sourceUrl = 'git@github.com:jaxlyx/Better_CRF.git'
$targetUrl = 'git@github.com:Wenlab/Better_CRF.git'
if ($HttpsProxy) {
    if ($UseSsh443) { throw 'Choose either HttpsProxy or UseSsh443.' }
    $sourceUrl = 'https://github.com/jaxlyx/Better_CRF.git'
    $targetUrl = 'https://github.com/Wenlab/Better_CRF.git'
}
$repoRoot = Split-Path -Parent $PSScriptRoot
$cacheParent = Join-Path $repoRoot 'outputs/mirrors'
$mirrorPath = Join-Path $cacheParent 'Better_CRF.git'

function Invoke-Git {
    param([string[]]$Arguments)
    $options = @()
    if ($UseSsh443) {
        $options = @('-c', 'core.sshCommand=ssh -o HostName=ssh.github.com -p 443 -o HostKeyAlias=github.com -o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=2')
    } elseif ($HttpsProxy) {
        $options = @('-c', "http.proxy=$HttpsProxy")
    }
    & git @options @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Git failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $mirrorPath)) {
    New-Item -ItemType Directory -Path $cacheParent -Force | Out-Null
    # Seed from existing local Git objects, then fetch the published source.
    Invoke-Git -Arguments @('clone', '--mirror', '--no-hardlinks', $repoRoot, $mirrorPath)
    Invoke-Git -Arguments @('-C', $mirrorPath, 'remote', 'set-url', 'origin', $sourceUrl)
}

$bare = (& git -C $mirrorPath rev-parse --is-bare-repository)
if ($LASTEXITCODE -ne 0 -or $bare -ne 'true') {
    throw 'The mirror cache must be a bare repository.'
}
$actualSource = (& git -C $mirrorPath remote get-url origin)
if ($LASTEXITCODE -ne 0 -or $actualSource -notin @('git@github.com:jaxlyx/Better_CRF.git', 'https://github.com/jaxlyx/Better_CRF.git')) {
    throw 'The cached repository does not use the expected personal source URL.'
}
if ($actualSource -ne $sourceUrl) {
    Invoke-Git -Arguments @('-C', $mirrorPath, 'remote', 'set-url', 'origin', $sourceUrl)
}

Invoke-Git -Arguments @('-C', $mirrorPath, 'fetch', '--prune', 'origin')
$remotes = @(& git -C $mirrorPath remote)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect cached repository remotes.' }
if ($remotes -contains 'wenlab') {
    $actualTarget = (& git -C $mirrorPath remote get-url wenlab)
    if ($LASTEXITCODE -ne 0 -or $actualTarget -notin @('git@github.com:Wenlab/Better_CRF.git', 'https://github.com/Wenlab/Better_CRF.git')) {
        throw 'The cached repository does not use the expected Wenlab target URL.'
    }
    if ($actualTarget -ne $targetUrl) {
        Invoke-Git -Arguments @('-C', $mirrorPath, 'remote', 'set-url', 'wenlab', $targetUrl)
    }
} else {
    Invoke-Git -Arguments @('-C', $mirrorPath, 'remote', 'add', 'wenlab', $targetUrl)
}

$pushArguments = @('-C', $mirrorPath, 'push', '--atomic', '--prune')
if ($DryRun) { $pushArguments += '--dry-run' }
$pushArguments += @('wenlab', '+refs/heads/*:refs/heads/*', '+refs/tags/*:refs/tags/*')
Invoke-Git -Arguments $pushArguments
