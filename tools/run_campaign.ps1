$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'
$runner = Join-Path $repo 'run_experiment.py'
$profilePath = Join-Path $repo 'settings\experiment.json'
$ablationsProfilePath = Join-Path $repo 'settings\ablations.json'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Experiment Python was not found at $python"
}
$experimentPreset = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
$models = [ordered]@{
    gemini_flash_lite     = @{ Output = 'flash-high'; Thinking = 'high' }
    gemini_flash_lite_low = @{ Output = 'flash-low'; Thinking = 'low'; ExplicitOnly = $true }
    gemini_hydrogen       = @{ Output = 'hydrogen' }
    cloudflare_llama      = @{ Output = 'llama' }
    cloudflare_mistral    = @{ Output = 'mistral' }
}
$ablationSpecs = [ordered]@{
    no_struct      = @{ Output = 'no-struct' }
    fixed_interval = @{ Output = 'fixed-interval' }
    no_history     = @{ Output = 'no-history' }
}
$offlineMethods = @('baseline', 'random', 'greedy', 'fixed_dr')
$llmMethods = @('single', 'multi')
$allMethods = $offlineMethods + $llmMethods
$interruptCodes = @([int64]130, [int64]-2, [int64]-15, [int64]-1073741510, [int64]3221225786)

$ResultRoot = ''
$ConfirmFreeTier = $false
$DryRun = $false
$Watch = $false
$Once = $false
$MaxRetries = 2
$maxRetriesExplicit = $false
$isAllMode = $false
$sawAll = $false
$sawAblations = $false
$queueItems = @()
$pendingPipelines = @()
$pendingModels = @()
$parseMode = 'pipeline'

function Read-NonNegativeInt([string]$Value, [string]$FlagName) {
    $parsed = 0
    if (-not [int]::TryParse($Value, [ref]$parsed) -or $parsed -lt 0) {
        throw "Invalid integer '$Value' for $FlagName. Expected a non-negative integer."
    }
    return $parsed
}

function Flush-PendingGroup {
    if ($script:pendingPipelines.Count -eq 0 -and $script:pendingModels.Count -eq 0) {
        return
    }
    if ($script:pendingPipelines.Count -eq 0) {
        throw 'Use -Model with single or multi.'
    }
    $hasBareLlm = $false
    foreach ($entry in $script:pendingPipelines) {
        if ($entry -eq 'all') {
            $script:sawAll = $true
        } elseif ($entry -eq 'ablations') {
            $script:sawAblations = $true
        } elseif ($ablationSpecs.Contains($entry)) {
            $script:queueItems += [pscustomobject]@{ Method = 'single'; Variant = 'gemini_hydrogen'; Ablation = $entry }
        } elseif ($entry -in $offlineMethods) {
            $script:queueItems += [pscustomobject]@{ Method = $entry.ToLowerInvariant(); Variant = ''; Ablation = '' }
        } elseif ($entry -match '^(single|multi)[:/](.+)$') {
            $method = $matches[1]
            $pairModel = $matches[2]
            if (-not $models.Contains($pairModel)) {
                throw "Unknown model '$pairModel' in '$entry'. Expected one of: $($models.Keys -join ', ')"
            }
            $script:queueItems += [pscustomobject]@{ Method = $method; Variant = $pairModel; Ablation = '' }
        } elseif ($entry -in $llmMethods) {
            $hasBareLlm = $true
            if ($script:pendingModels.Count -eq 0) {
                throw 'Specify -Model for single and multi.'
            }
            foreach ($selectedModel in $script:pendingModels) {
                $script:queueItems += [pscustomobject]@{ Method = $entry; Variant = $selectedModel; Ablation = '' }
            }
        } else {
            throw "Invalid pipeline '$entry'. Expected one of: baseline, random, greedy, fixed_dr, single, multi, all, ablations, $($ablationSpecs.Keys -join ', ') (or single:<model> / multi:<model>)."
        }
    }
    if ($script:pendingModels.Count -gt 0 -and -not $hasBareLlm) {
        throw 'Use -Model with single or multi.'
    }
    $script:pendingPipelines = @()
    $script:pendingModels = @()
}

function Split-TokenItem($Value) {
    foreach ($item in @($Value)) {
        if ($null -eq $item) { continue }
        foreach ($part in ([string]$item -split ',')) {
            $trimmed = $part.Trim()
            if ($trimmed) { $trimmed }
        }
    }
}

$expandedArgs = @()
foreach ($rawArg in $args) {
    if ($rawArg -is [string] -and $rawArg -match '^(-(pipeline|model|resultroot|maxretries|retries)):(.*)$') {
        $expandedArgs += $matches[1], $matches[3]
    } else {
        $expandedArgs += ,$rawArg
    }
}

$i = 0
while ($i -lt $expandedArgs.Count) {
    $raw = $expandedArgs[$i]
    $token = [string]$raw
    if ($raw -is [string] -and $token -match '^-([A-Za-z]+)(?::(.*))?$') {
        $flag = $matches[1].ToLowerInvariant()
        $hasInline = $token.Contains(':')
        $inline = if ($hasInline) { $matches[2] } else { $null }
        switch ($flag) {
            'pipeline' {
                if ($pendingPipelines.Count -gt 0 -and $pendingModels.Count -gt 0) {
                    Flush-PendingGroup
                }
                $parseMode = 'pipeline'
            }
            'model'           { $parseMode = 'model' }
            'resultroot' {
                if ($i + 1 -ge $expandedArgs.Count) { throw 'Missing value for -ResultRoot.' }
                $i++
                $ResultRoot = [string]$expandedArgs[$i]
            }
            'maxretries' {
                if ($i + 1 -ge $expandedArgs.Count) { throw 'Missing value for -MaxRetries.' }
                $i++
                $MaxRetries = Read-NonNegativeInt ([string]$expandedArgs[$i]) '-MaxRetries'
                $maxRetriesExplicit = $true
            }
            'retries' {
                if ($i + 1 -ge $expandedArgs.Count) { throw 'Missing value for -Retries.' }
                $i++
                $MaxRetries = Read-NonNegativeInt ([string]$expandedArgs[$i]) '-Retries'
                $maxRetriesExplicit = $true
            }
            'confirmfreetier' { $ConfirmFreeTier = if ($hasInline) { [System.Convert]::ToBoolean($inline) } else { $true } }
            'dryrun'          { $DryRun = if ($hasInline) { [System.Convert]::ToBoolean($inline) } else { $true } }
            'watch'           { $Watch = if ($hasInline) { [System.Convert]::ToBoolean($inline) } else { $true } }
            'once'            { $Once = if ($hasInline) { [System.Convert]::ToBoolean($inline) } else { $true } }
            default           { throw "Unknown option: $token" }
        }
        $i++
        continue
    }

    foreach ($part in @(Split-TokenItem $raw)) {
        if ($part -eq 'all' -or $part -eq 'ablations' -or $ablationSpecs.Contains($part) -or $part -in $allMethods -or $part -match '^(single|multi)[:/](.+)$') {
            if ($pendingModels.Count -gt 0 -and $pendingPipelines.Count -gt 0) {
                Flush-PendingGroup
            }
            $parseMode = 'pipeline'
            $pendingPipelines += $part
        } elseif ($models.Contains($part)) {
            $parseMode = 'model'
            $pendingModels += $part
        } elseif ($parseMode -eq 'model') {
            throw "Unknown model '$part'. Expected one of: $($models.Keys -join ', ')"
        } else {
            throw "Unknown pipeline or model queue entry: '$part'"
        }
    }
    $i++
}
Flush-PendingGroup

if (-not $ResultRoot) {
    $ResultRoot = Join-Path $repo 'Result'
}
$ResultRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($ResultRoot)

if (($sawAll -and $sawAblations) -or ($sawAll -and $queueItems.Count -gt 0) -or ($sawAblations -and $queueItems.Count -gt 0)) {
    throw "Use '-Pipeline all' or '-Pipeline ablations' alone, or list explicit pipelines/ablations in the queue."
}
if (-not $sawAll -and -not $sawAblations -and $queueItems.Count -eq 0) {
    throw 'Specify -Pipeline (for example: baseline, random, greedy, fixed_dr, single, multi, all, ablations, or an ablation).'
}
$isAllMode = $sawAll
$fixedDrOnly = $queueItems.Count -eq 1 -and $queueItems[0].Method -eq 'fixed_dr'

if ($Watch) {
    if ((-not $fixedDrOnly -and -not $isAllMode -and -not $sawAblations) -or $DryRun -or $ConfirmFreeTier -or $maxRetriesExplicit) {
        throw 'Use -Watch with -Pipeline fixed_dr, -Pipeline all or -Pipeline ablations, optionally -ResultRoot or -Once.'
    }
    $watchArgs = @('--output', $ResultRoot)
    if ($isAllMode -or $fixedDrOnly) {
        $watchArgs += @('--fixed-dr-profile', $profilePath)
    }
    if ($isAllMode) {
        $watchArgs += @('--profile', $profilePath)
        foreach ($variant in $models.Keys) {
            $entry = $models[$variant]
            $value = "$variant=$($entry.Output)"
            if ($entry.Thinking) { $value += "=$($entry.Thinking)" }
            $watchArgs += @('--variant', $value)
        }
        if (Test-Path -LiteralPath $ablationsProfilePath -PathType Leaf) {
            $watchArgs += @('--ablations-profile', $ablationsProfilePath)
        }
    } elseif ($sawAblations) {
        if (-not (Test-Path -LiteralPath $ablationsProfilePath -PathType Leaf)) {
            throw "Ablations profile was not found at $ablationsProfilePath"
        }
        $watchArgs += @('--ablations-profile', $ablationsProfilePath)
    }
    if ($Once) { $watchArgs += '--once' }
    & $python -X utf8 (Join-Path $PSScriptRoot 'watch_campaign.py') @watchArgs
    exit $LASTEXITCODE
}

if ($Once) {
    throw 'Use -Once with -Watch.'
}

$hasAblationsQueue = $sawAblations -or [bool]($queueItems | Where-Object { $_.Ablation })
$ablationsPreset = $null
if ($hasAblationsQueue) {
    if (-not (Test-Path -LiteralPath $ablationsProfilePath -PathType Leaf)) {
        throw "Ablations profile was not found at $ablationsProfilePath"
    }
    $ablationsPreset = Get-Content -LiteralPath $ablationsProfilePath -Raw | ConvertFrom-Json
}

$needsFreeTier = $isAllMode -or $sawAblations -or [bool]($queueItems | Where-Object { $_.Method -in $llmMethods -or $_.Ablation })
if ($needsFreeTier -and -not ($ConfirmFreeTier -or $DryRun)) {
    throw 'Confirm the credentials are on the Free Tier, then pass -ConfirmFreeTier.'
}

function New-RunArgs([string]$Seed, [string]$Method, [string]$Variant, [string]$Ablation = '') {
    if ($Ablation) {
        $ablationRoot = if ($ablationsPreset.provenance.ablation_root) { [string]$ablationsPreset.provenance.ablation_root } else { 'stage3' }
        $output = Join-Path (Join-Path $ResultRoot $ablationRoot) $ablationSpecs[$Ablation].Output
        $runArgs = @(
            '--profile', $ablationsProfilePath,
            '--pipeline', $Method,
            '--seed', $Seed,
            '--workers', '1',
            '--live',
            '--model', $Variant,
            '--ablation', $Ablation
        )
        if ($ConfirmFreeTier) { $runArgs += '--confirm-free-tier' }
        $runArgs += @('--output', $output)
        if ($DryRun) {
            $runArgs += '--dry-run'
        } else {
            $runArgs += @('--failure-report', (Join-Path $ResultRoot 'run_failures.jsonl'))
        }
        return ,$runArgs
    }
    $output = $ResultRoot
    $runArgs = @(
        '--profile', $profilePath,
        '--pipeline', $Method,
        '--seed', $Seed,
        '--workers', '1',
        '--live'
    )
    if ($Method -eq 'fixed_dr') {
        $runArgs += '--fixed-dr-campaign'
    }
    if ($Variant) {
        $variantSettings = $models[$Variant]
        $output = Join-Path $output $variantSettings.Output
        $runArgs += @('--model', $Variant)
        if ($variantSettings.Thinking) {
            $runArgs += @('--thinking-level', $variantSettings.Thinking)
        }
        if ($ConfirmFreeTier) { $runArgs += '--confirm-free-tier' }
    }
    $runArgs += @('--output', $output)
    if ($DryRun) {
        $runArgs += '--dry-run'
    } else {
        $runArgs += @('--failure-report', (Join-Path $ResultRoot 'run_failures.jsonl'))
    }
    return ,$runArgs
}

$campaignLock = $null
try {
    if (-not $DryRun) {
        $stateDir = Join-Path $repo 'tmp'
        [void][System.IO.Directory]::CreateDirectory($stateDir)
        try {
            $campaignLock = [System.IO.File]::Open(
                (Join-Path $stateDir 'run_campaign.lock'),
                [System.IO.FileMode]::OpenOrCreate,
                [System.IO.FileAccess]::ReadWrite,
                [System.IO.FileShare]::None
            )
        } catch [System.IO.IOException] {
            throw 'Another campaign launcher holds the lock. Run one campaign at a time for serial timings.'
        }
    }
    $tasks = @()
    $isBatchMode = $isAllMode -or $sawAblations
    if ($isAllMode) {
        foreach ($seed in $experimentPreset.provenance.seeds) {
            foreach ($method in $experimentPreset.provenance.pipeline_order) {
                $variants = if ($method -in $llmMethods) {
                    $models.Keys | Where-Object { -not $models[$_].ExplicitOnly }
                } else {
                    @('')
                }
                foreach ($variant in $variants) {
                    $label = if ($variant) { "[seed $seed] $method/$variant" } else { "[seed $seed] $method" }
                    $tasks += [pscustomobject]@{
                        Label        = $label
                        Method       = $method
                        Variant      = $variant
                        Ablation     = ''
                        PendingSeeds = @([string]$seed)
                        LastCode     = 0
                    }
                }
            }
        }
    } elseif ($sawAblations) {
        $baseMethod = if ($ablationsPreset.provenance.base_pipeline) { [string]$ablationsPreset.provenance.base_pipeline } else { 'single' }
        $baseModel = if ($ablationsPreset.provenance.base_model) { [string]$ablationsPreset.provenance.base_model } else { 'gemini_hydrogen' }
        foreach ($seed in $ablationsPreset.provenance.seeds) {
            foreach ($ablation in $ablationsPreset.provenance.ablations) {
                if (-not $ablationSpecs.Contains($ablation)) {
                    throw "Unknown ablation '$ablation' in $ablationsProfilePath"
                }
                $tasks += [pscustomobject]@{
                    Label        = "[seed $seed] ablations/$ablation"
                    Method       = $baseMethod
                    Variant      = $baseModel
                    Ablation     = $ablation
                    PendingSeeds = @([string]$seed)
                    LastCode     = 0
                }
            }
        }
    } else {
        $allSeeds = @($experimentPreset.provenance.seeds | ForEach-Object { [string]$_ })
        $ablationSeeds = if ($ablationsPreset) { @($ablationsPreset.provenance.seeds | ForEach-Object { [string]$_ }) } else { $allSeeds }
        $baseMethod = if ($ablationsPreset -and $ablationsPreset.provenance.base_pipeline) { [string]$ablationsPreset.provenance.base_pipeline } else { 'single' }
        $baseModel = if ($ablationsPreset -and $ablationsPreset.provenance.base_model) { [string]$ablationsPreset.provenance.base_model } else { 'gemini_hydrogen' }
        foreach ($item in $queueItems) {
            if ($item.Ablation) {
                $tasks += [pscustomobject]@{
                    Label        = "ablations/$($item.Ablation)"
                    Method       = $baseMethod
                    Variant      = $baseModel
                    Ablation     = $item.Ablation
                    PendingSeeds = @($ablationSeeds)
                    LastCode     = 0
                }
            } else {
                $label = if ($item.Variant) { "$($item.Method)/$($item.Variant)" } else { $item.Method }
                $tasks += [pscustomobject]@{
                    Label        = $label
                    Method       = $item.Method
                    Variant      = $item.Variant
                    Ablation     = ''
                    PendingSeeds = @($allSeeds)
                    LastCode     = 0
                }
            }
        }
    }

    $pendingTasks = @($tasks)
    $hadRetry = $false
    for ($round = 0; $round -le $MaxRetries -and $pendingTasks.Count -gt 0; $round++) {
        if ($round -gt 0) {
            $hadRetry = $true
            $retryLabels = ($pendingTasks | ForEach-Object { $_.Label }) -join ', '
            Write-Host "[queue retry $round/$MaxRetries] retrying $($pendingTasks.Count) unfinished item(s): $retryLabels"
        }
        $showQueueProgress = ($round -gt 0) -or (-not $isBatchMode -and $pendingTasks.Count -gt 1)
        $nextPending = @()
        for ($taskIdx = 0; $taskIdx -lt $pendingTasks.Count; $taskIdx++) {
            $task = $pendingTasks[$taskIdx]
            if ($showQueueProgress) {
                Write-Host "[queue $($taskIdx + 1)/$($pendingTasks.Count)] start $($task.Label)"
            }
            $failed = $false
            for ($seedIdx = 0; $seedIdx -lt $task.PendingSeeds.Count; $seedIdx++) {
                $seed = $task.PendingSeeds[$seedIdx]
                $runArgs = New-RunArgs $seed $task.Method $task.Variant $task.Ablation
                if ($task.Ablation) {
                    Write-Host "[seed $seed] $($task.Method) $($task.Variant) [$($task.Ablation)]"
                } else {
                    Write-Host "[seed $seed] $($task.Method) $($task.Variant)"
                }
                & $python $runner @runArgs
                $code = if ($null -eq $LASTEXITCODE) { 1 } else { [int]$LASTEXITCODE }
                if ($code -ne 0) {
                    if ([int64]$code -in $interruptCodes) {
                        exit $code
                    }
                    $task.LastCode = $code
                    $task.PendingSeeds = @($task.PendingSeeds[$seedIdx..($task.PendingSeeds.Count - 1)])
                    $failed = $true
                    $nextPending += $task
                    if ($taskIdx + 1 -lt $pendingTasks.Count) {
                        Write-Host "[queue $($taskIdx + 1)/$($pendingTasks.Count)] $($task.Label) exited with code $code at seed $seed; advancing to next queued item."
                    } else {
                        Write-Host "[queue $($taskIdx + 1)/$($pendingTasks.Count)] $($task.Label) exited with code $code at seed $seed."
                    }
                    break
                }
            }
            if (-not $failed) {
                $task.LastCode = 0
                $task.PendingSeeds = @()
            }
        }
        $pendingTasks = @($nextPending)
    }

    $firstFailure = 0
    foreach ($task in $tasks) {
        if ($task.LastCode -ne 0) {
            $firstFailure = $task.LastCode
            break
        }
    }
    if ((-not $isBatchMode -and $tasks.Count -gt 1) -or $hadRetry -or $firstFailure -ne 0) {
        Write-Host '[queue summary]'
        if ($isBatchMode) {
            $okCount = @($tasks | Where-Object { $_.LastCode -eq 0 }).Count
            Write-Host "  $okCount/$($tasks.Count) items -> ok (exit 0)"
            foreach ($task in ($tasks | Where-Object { $_.LastCode -ne 0 })) {
                Write-Host "  $($task.Label) -> exited (code $($task.LastCode))"
            }
        } else {
            foreach ($task in $tasks) {
                $statusText = if ($task.LastCode -eq 0) { 'ok (exit 0)' } else { "exited (code $($task.LastCode))" }
                Write-Host "  $($task.Label) -> $statusText"
            }
        }
    }
    if ($firstFailure -ne 0) { exit $firstFailure }
} finally {
    if ($campaignLock) { $campaignLock.Dispose() }
}
