[CmdletBinding()]
param(
    [ValidateSet("preflight", "smoke", "pilot", "evaluate", "oracle", "summarize")]
    [string]$Phase = "preflight",
    [switch]$Go,
    [string]$Python,
    [string]$SourceCheckpoint,
    [string]$DataPath,
    [string]$OutputRoot,
    [int]$Seed = 42,
    [int]$BatchSize = 8,
    [int]$SmokeSteps = 5,
    [int]$PilotSteps = 250
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ModelRoot = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$RepoRoot = (Resolve-Path (Join-Path $ModelRoot "..\..")).Path

if ([string]::IsNullOrWhiteSpace($Python)) {
    $Candidates = @(
        (Join-Path $RepoRoot ".venv-win\Scripts\python.exe"),
        (Join-Path $RepoRoot ".venv\Scripts\python.exe")
    )
    $Python = $Candidates | Where-Object { Test-Path -LiteralPath $_ } |
        Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($Python)) {
        $Python = "python"
    }
}
if ([string]::IsNullOrWhiteSpace($SourceCheckpoint)) {
    $SourceCheckpoint = Join-Path $ModelRoot (
        "checkpoints\arc1_smallest20_xs_10xexamples_seed42\" +
        "w256_r4\step_5610"
    )
}
if ([string]::IsNullOrWhiteSpace($DataPath)) {
    $DataPath = Join-Path $ModelRoot "data\arc1_smallest20_aug4"
}
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $OutputRoot = Join-Path $ModelRoot (
        "results\active_token_router_local_20260809_v2"
    )
}

function Assert-Positive([string]$Name, [int]$Value) {
    if ($Value -le 0) {
        throw "$Name must be positive; found $Value"
    }
}

function Invoke-Python([string[]]$Arguments) {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Assert-Preflight {
    Assert-Positive "BatchSize" $BatchSize
    Assert-Positive "SmokeSteps" $SmokeSteps
    Assert-Positive "PilotSteps" $PilotSteps
    if (-not (Test-Path -LiteralPath $SourceCheckpoint -PathType Leaf)) {
        throw "Missing source checkpoint: $SourceCheckpoint"
    }
    if (-not (Test-Path -LiteralPath $DataPath -PathType Container)) {
        throw "Missing ARC subset: $DataPath"
    }
    Push-Location $ModelRoot
    try {
        Invoke-Python @(
            "-c",
            "import torch; assert torch.cuda.is_available(); " +
            "print(torch.cuda.get_device_name(0)); " +
            "print(round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2), 'GiB')"
        )
        Invoke-Python @(
            "-m", "pytest", "-q",
            "tests/test_active_token_workspace.py",
            "tests/test_routed_loop_controller.py",
            "tests/test_routed_loop_controller_integration.py",
            "tests/test_active_token_experiment_manifest.py",
            "tests/test_summarize_active_token_experiment.py"
        )
        Invoke-Python @(
            "scripts/active_token_experiment_manifest.py",
            "--source-checkpoint", $SourceCheckpoint,
            "--data-path", $DataPath,
            "--output-root", $OutputRoot,
            "--seed", "$Seed",
            "--batch-size", "$BatchSize",
            "--smoke-steps", "$SmokeSteps",
            "--pilot-steps", "$PilotSteps"
        )
    }
    finally {
        Pop-Location
    }
    Write-Host "Preflight passed. No training was run."
}

function Get-Config([string]$Arm) {
    if ($Arm -eq "dense") {
        return "cfg_local_arc1_smallest20_support_w256_dense_eval"
    }
    if ($Arm -eq "active_token") {
        return (
            "cfg_local_arc1_smallest20_support_" +
            "w256_active_token_router_eval"
        )
    }
    if ($Arm -eq "option_loop") {
        return (
            "cfg_local_arc1_smallest20_support_" +
            "w256_option_critic_eval"
        )
    }
    throw "Unknown arm: $Arm"
}

function Invoke-TrainingArm(
    [string]$Arm,
    [string]$Stage,
    [int]$Steps
) {
    $Config = Get-Config $Arm
    $RunDir = Join-Path $OutputRoot "$Stage\seed$Seed\$Arm"
    $Report = Join-Path $RunDir "finetune_report.json"
    if (Test-Path -LiteralPath $Report -PathType Leaf) {
        Write-Host "Reusing completed $Arm $Stage run: $Report"
        return
    }
    if (Test-Path -LiteralPath $RunDir) {
        $Existing = Get-ChildItem -LiteralPath $RunDir -Force |
            Select-Object -First 1
        if ($null -ne $Existing) {
            throw (
                "Incomplete run directory exists: $RunDir. " +
                "Resume it explicitly or choose another OutputRoot."
            )
        }
    }
    New-Item -ItemType Directory -Path $RunDir -Force | Out-Null
    Write-Host "Training arm=$Arm stage=$Stage steps=$Steps seed=$Seed"
    Push-Location $ModelRoot
    try {
        Invoke-Python @(
            "finetune_checkpoint.py",
            "--config-name", $Config,
            "--checkpoint", $SourceCheckpoint,
            "--data-path", $DataPath,
            "--output-dir", $RunDir,
            "--adapt-epochs", "2000",
            "--max-steps", "$Steps",
            "--checkpoint-every", "$Steps",
            "--recovery-keep", "2",
            "--ema-rate", "0.99",
            "--log-every", "5",
            "--wandb-mode", "disabled",
            "global_batch_size=$BatchSize",
            "seed=$Seed",
            "eval_seed=4242",
            "lr=0.0003",
            "lr_warmup_steps=25",
            "lr_min_ratio=1.0",
            "run_name=atrr_${Stage}_${Arm}_seed${Seed}"
        )
    }
    finally {
        Pop-Location
    }
}

function Invoke-EvaluationArm([string]$Arm, [string]$Stage, [int]$Step) {
    $Config = Get-Config $Arm
    $RunDir = Join-Path $OutputRoot "$Stage\seed$Seed\$Arm"
    $Checkpoint = Join-Path $RunDir "step_$Step"
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Missing checkpoint for evaluation: $Checkpoint"
    }
    $EvalDir = Join-Path $RunDir "evaluation"
    $HydraDataPath = $DataPath.Replace("\", "/")
    New-Item -ItemType Directory -Path $EvalDir -Force | Out-Null
    Push-Location $ModelRoot
    try {
        Invoke-Python @(
            "evaluate_checkpoint.py",
            "--config-name", $Config,
            "--checkpoint", $Checkpoint,
            "--output-dir", $EvalDir,
            "--split", "test",
            "--step", "$Step",
            "data_paths=['$HydraDataPath']",
            "data_paths_test=['$HydraDataPath']",
            "global_batch_size=$BatchSize",
            "eval_seed=4242",
            "eval_save_outputs=[per_example_lm_loss,puzzle_identifiers]"
        )
    }
    finally {
        Pop-Location
    }
}

function Invoke-OpcodeOracle([int]$Step) {
    $Config = Get-Config "active_token"
    $RunDir = Join-Path $OutputRoot "pilot\seed$Seed\active_token"
    $Checkpoint = Join-Path $RunDir "step_$Step"
    if (-not (Test-Path -LiteralPath $Checkpoint -PathType Leaf)) {
        throw "Missing active-token checkpoint for oracle: $Checkpoint"
    }
    $HydraDataPath = $DataPath.Replace("\", "/")
    foreach ($Opcode in 0..3) {
        $EvalDir = Join-Path $RunDir "oracle_opcode_$Opcode"
        New-Item -ItemType Directory -Path $EvalDir -Force | Out-Null
        Push-Location $ModelRoot
        try {
            Invoke-Python @(
                "evaluate_checkpoint.py",
                "--config-name", $Config,
                "--checkpoint", $Checkpoint,
                "--output-dir", $EvalDir,
                "--split", "test",
                "--step", "$Step",
                "data_paths=['$HydraDataPath']",
                "data_paths_test=['$HydraDataPath']",
                "global_batch_size=$BatchSize",
                "eval_seed=4242",
                "eval_save_outputs=[per_example_lm_loss,puzzle_identifiers]",
                "arch.routed_loop_controller_active_token_forced_opcode=$Opcode"
            )
        }
        finally {
            Pop-Location
        }
    }
}

function Write-AuthorizationRecord {
    $RecordPath = Join-Path $OutputRoot "authorization_record.json"
    if (Test-Path -LiteralPath $RecordPath -PathType Leaf) {
        return
    }
    $ManifestPath = Join-Path $OutputRoot "preflight_manifest.json"
    $Manifest = Get-Content -Raw -LiteralPath $ManifestPath |
        ConvertFrom-Json
    $Record = [ordered]@{
        format_version = 1
        authorized_at_utc = [DateTime]::UtcNow.ToString("o")
        authorization_assertion = (
            "The -Go switch records that the operator granted the " +
            "conversation-level 'Go' authorization defined by the protocol."
        )
        experiment_fingerprint = $Manifest.experiment_fingerprint
        first_authorized_phase = $Phase
        seed = $Seed
        batch_size = $BatchSize
        smoke_steps = $SmokeSteps
        pilot_steps = $PilotSteps
    }
    $Record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $RecordPath
}

Assert-Preflight
if ($Phase -eq "preflight") {
    exit 0
}
if ($Phase -eq "summarize") {
    Push-Location $ModelRoot
    try {
        Invoke-Python @(
            "scripts/summarize_active_token_experiment.py",
            "--output-root", $OutputRoot
        )
    }
    finally {
        Pop-Location
    }
    exit 0
}
if (-not $Go) {
    throw (
        "Training/evaluation is gated. Re-run with -Go only after the user " +
        "has authorized the research program by replying 'Go'."
    )
}
Write-AuthorizationRecord

if ($Phase -eq "smoke") {
    foreach ($Arm in @("dense", "option_loop", "active_token")) {
        Invoke-TrainingArm $Arm "smoke" $SmokeSteps
    }
    exit 0
}
if ($Phase -eq "pilot") {
    foreach ($Arm in @("dense", "option_loop", "active_token")) {
        Invoke-TrainingArm $Arm "pilot" $PilotSteps
    }
    exit 0
}
if ($Phase -eq "evaluate") {
    foreach ($Arm in @("dense", "option_loop", "active_token")) {
        Invoke-EvaluationArm $Arm "pilot" $PilotSteps
    }
}
if ($Phase -eq "oracle") {
    Invoke-OpcodeOracle $PilotSteps
}
