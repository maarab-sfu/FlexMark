# One-time setup for FlexMark training on a Windows PC with an NVIDIA GPU.
# Run from the repo root in "Anaconda PowerShell Prompt" (or any PowerShell with conda on PATH):
#   powershell -ExecutionPolicy Bypass -File training\windows\setup.ps1
# Optional: -DataDir D:\datasets\coco  -CudaTag cu124  -SkipDownload
param(
    [string]$EnvName = "flexmark",
    [string]$CudaTag = "cu124",          # match your driver: cu118, cu121, cu124, cu126 ...
    [string]$DataDir = "data\coco",
    [switch]$SkipDownload
)
$ErrorActionPreference = "Stop"

Write-Host "== 1/4 GPU check" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed: is the NVIDIA driver installed?" }

Write-Host "== 2/4 conda env '$EnvName'" -ForegroundColor Cyan
$envs = conda env list | Out-String
if ($envs -notmatch "(?m)^$EnvName\s") { conda create -y -n $EnvName python=3.11 }
conda run -n $EnvName python -m pip install --upgrade pip
conda run -n $EnvName pip install torch torchvision --index-url "https://download.pytorch.org/whl/$CudaTag"
conda run -n $EnvName pip install -r training\requirements.txt

Write-Host "== 3/4 PyTorch sees the GPU?" -ForegroundColor Cyan
conda run -n $EnvName python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.__version__, torch.cuda.get_device_name(0))"

if (-not $SkipDownload) {
    Write-Host "== 4/4 COCO train2017 (~18 GB download, ~19 GB on disk) -> $DataDir" -ForegroundColor Cyan
    conda run -n $EnvName python training\train.py --data-dir $DataDir --download-coco train2017 --download-only
} else {
    Write-Host "== 4/4 skipped COCO download" -ForegroundColor Yellow
}
Write-Host "Setup done. Next: training\windows\train_paper.ps1" -ForegroundColor Green
