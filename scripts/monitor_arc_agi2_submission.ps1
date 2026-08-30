param(
    [datetime]$StartAtUtc = [datetime]::Parse('2026-08-11T02:47:00Z').ToUniversalTime(),
    [int]$PollMinutes = 10
)

$ErrorActionPreference = 'Stop'
$competition = 'arc-prize-2026-arc-agi-2'
$targetRef = '55419260'
$submittedAtUtc = [datetime]::Parse('2026-08-11T00:45:25.057Z').ToUniversalTime()
$description = 'Notebook 93k qwen 4b final L=64,128 noemb/lm n=2/2 5e-5 | Version 5'
$kaggle = '/home/jcole75/.local/bin/kaggle'
$stateDir = Join-Path $env:USERPROFILE '.codex\automations\watch-current-arc-agi-2-submission-runtime'
$logPath = Join-Path $stateDir 'monitor.log'
$finalPath = Join-Path $stateDir 'final-status.json'

New-Item -ItemType Directory -Force -Path $stateDir | Out-Null

function Write-MonitorLog([string]$Message) {
    $line = '{0} {1}' -f ([datetime]::UtcNow.ToString('o')), $Message
    Add-Content -LiteralPath $logPath -Value $line
}

$delay = $StartAtUtc - [datetime]::UtcNow
if ($delay.TotalSeconds -gt 0) {
    Write-MonitorLog "Waiting until $($StartAtUtc.ToString('o')) to begin polling ref $targetRef."
    Start-Sleep -Seconds ([math]::Ceiling($delay.TotalSeconds))
}

while ($true) {
    $polledAt = [datetime]::UtcNow
    $csv = & wsl.exe -d Ubuntu-24.04 -- $kaggle competitions submissions $competition -v 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-MonitorLog "Kaggle CLI failed: $($csv -join ' ')"
        Start-Sleep -Seconds ($PollMinutes * 60)
        continue
    }

    $rows = ($csv -join "`n") | ConvertFrom-Csv
    $row = $rows | Where-Object { $_.ref -eq $targetRef } | Select-Object -First 1
    if (-not $row) {
        Write-MonitorLog "Target ref $targetRef was not present; retrying without switching targets."
        Start-Sleep -Seconds ($PollMinutes * 60)
        continue
    }

    $status = $row.status -replace '^SubmissionStatus\.', ''
    $elapsed = $polledAt - $submittedAtUtc
    $runtime = '{0:00}:{1:00}:{2:00}' -f [math]::Floor($elapsed.TotalHours), $elapsed.Minutes, $elapsed.Seconds
    Write-MonitorLog "ref=$targetRef status=$status publicScore=$($row.publicScore) elapsed=$runtime description=$description"

    if ($status -in @('COMPLETE', 'FAILED', 'ERROR', 'CANCELLED')) {
        $result = [ordered]@{
            ref = $targetRef
            description = $description
            submittedAtUtc = $submittedAtUtc.ToString('o')
            completedStatusObservedAtUtc = $polledAt.ToString('o')
            elapsed = $runtime
            status = $status
            publicScore = $row.publicScore
            privateScore = $row.privateScore
        }
        $result | ConvertTo-Json | Set-Content -LiteralPath $finalPath
        & msg.exe $env:USERNAME "ARC-AGI-2 submission $targetRef finished: $status; public score $($row.publicScore); runtime $runtime" 2>$null
        break
    }

    Start-Sleep -Seconds ($PollMinutes * 60)
}
