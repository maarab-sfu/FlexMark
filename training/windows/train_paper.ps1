# Retrain FlexMark with the paper's settings (MMSys'24): run after setup.ps1.
#   powershell -ExecutionPolicy Bypass -File training\windows\train_paper.ps1
# Stage 1 trains the JPEG(Q80) U-Net surrogate, stage 2 trains FlexMark (50 epochs, 15k COCO images).
# Safe to stop with Ctrl+C: re-running resumes from the newest checkpoint.
param(
    [string]$EnvName = "flexmark",
    [string]$DataDir = "data\coco\train2017",
    [string]$Out = "runs\paper_alpha32",
    [int]$Alpha = 32,                    # 32 -> 16 bits, 16 -> 64 bits, 8 -> 256 bits
    [int]$SurrogateEpochs = 10,
    [int]$Workers = 4,
    [string]$PushToHub = ""              # e.g. your-hf-user/flexmark-weights (run `huggingface-cli login` first)
)
$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force -Path $Out | Out-Null

if (-not (Test-Path "surrogates\JPEG_model_80.pth")) {
    Write-Host "== Stage 1: JPEG surrogate" -ForegroundColor Cyan
    conda run --no-capture-output -n $EnvName python training\train_surrogate.py `
        --data-dir $DataDir --codec JPEG --quality 80 --epochs $SurrogateEpochs `
        --max-images 15000 --num-workers $Workers --out surrogates 2>&1 | Tee-Object -Append "$Out\surrogate.log"
} else { Write-Host "== Stage 1: surrogate already trained, skipping" -ForegroundColor Yellow }

Write-Host "== Stage 2: FlexMark (preset paper, alpha=$Alpha)" -ForegroundColor Cyan
$trainArgs = @("training\train.py", "--preset", "paper", "--alpha", $Alpha, "--data-dir", $DataDir,
               "--out", $Out, "--surrogate-dir", "surrogates", "--num-workers", $Workers)
$last = Get-ChildItem "$Out\checkpoints\model_*.pth" -ErrorAction SilentlyContinue |
        Sort-Object { [int]($_.BaseName -replace 'model_', '') } | Select-Object -Last 1
if ($last) { Write-Host "resuming from $($last.Name)"; $trainArgs += @("--resume", $last.FullName) }
if ($PushToHub) { $trainArgs += @("--push-to-hub", $PushToHub) }
conda run --no-capture-output -n $EnvName python @trainArgs 2>&1 | Tee-Object -Append "$Out\train.log"

Write-Host "Done. Checkpoint for the API: $Out\flexmark.pth" -ForegroundColor Green
