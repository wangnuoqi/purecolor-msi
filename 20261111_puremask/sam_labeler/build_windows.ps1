$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$AppRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $AppRoot
$LogPath = Join-Path $AppRoot "build_windows.log"
$TranscriptStarted = $false
try {
    Start-Transcript -Path $LogPath -Force | Out-Null
    $TranscriptStarted = $true
} catch {
    Write-Host "Transcript logging unavailable; continuing without transcript."
}

function Show-Stage([int]$Percent, [string]$Status) {
    Write-Progress -Activity "PureMaskSAM Windows build" -Status $Status -PercentComplete $Percent
    Write-Host ("[{0,3}%] {1}" -f $Percent, $Status)
}

try {
Show-Stage 2 "Checking Python"

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python launcher 'py' was not found. Install Python 3.10, 3.11, or 3.12 first."
}

if (-not (Test-Path ".venv")) {
    $PythonVersion = if ((py -0p | Select-String "3\.11")) { "3.11" } elseif ((py -0p | Select-String "3\.12")) { "3.12" } else { throw "Python 3.11 or 3.12 was not found." }
    py -$PythonVersion -m venv .venv
}

$Python = Join-Path $AppRoot ".venv\Scripts\python.exe"
& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed with exit code $LASTEXITCODE" }
& $Python -m pip install --upgrade setuptools
if ($LASTEXITCODE -ne 0) { throw "setuptools installation failed with exit code $LASTEXITCODE" }
& $Python -m pip install --index-url https://pypi.org/simple --upgrade wheel
if ($LASTEXITCODE -ne 0) { throw "wheel installation failed with exit code $LASTEXITCODE" }
Show-Stage 12 "Installing Python dependencies (Gradio / PyTorch / Pillow)"
& $Python -m pip install --index-url https://pypi.org/simple -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip dependency installation failed with exit code $LASTEXITCODE" }
& $Python -m pip install --index-url https://pypi.org/simple --upgrade pyinstaller
if ($LASTEXITCODE -ne 0) { throw "PyInstaller installation failed with exit code $LASTEXITCODE" }

$LocalSamZip = Join-Path $AppRoot "segment-anything-main.zip"
Show-Stage 48 "Installing SAM source"
if (Test-Path $LocalSamZip) {
    & $Python -m pip install --no-build-isolation --no-deps $LocalSamZip
} else {
    & $Python -m pip install --no-build-isolation --no-deps https://github.com/facebookresearch/segment-anything/archive/refs/heads/main.zip
}
if ($LASTEXITCODE -ne 0) { throw "SAM installation failed with exit code $LASTEXITCODE" }

$CheckpointDir = Join-Path $AppRoot "checkpoints"
$Checkpoint = Join-Path $CheckpointDir "sam_vit_b_01ec64.pth"
New-Item -ItemType Directory -Force -Path $CheckpointDir | Out-Null
if (-not (Test-Path $Checkpoint)) {
    Show-Stage 58 "Downloading SAM checkpoint"
    Invoke-WebRequest `
        -Uri "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth" `
        -OutFile $Checkpoint
}
Show-Stage 64 "Preparing PyInstaller output"

Get-Process -Name PureMaskSAM -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 2
foreach ($OldPath in @("build", "dist")) {
    if (-not (Test-Path $OldPath)) { continue }
    $removed = $false
    for ($attempt = 1; $attempt -le 5; $attempt++) {
        try {
            Remove-Item -Recurse -Force $OldPath -ErrorAction Stop
            $removed = $true
            break
        } catch {
            Write-Host ("Cleanup attempt {0}/5 failed for {1}; retrying..." -f $attempt, $OldPath)
            Start-Sleep -Seconds 3
        }
    }
    if (-not $removed) {
        throw "Cannot clean $OldPath. Close PureMaskSAM, Explorer previews, and antivirus scans, then rerun the build."
    }
}

Show-Stage 68 "Running PyInstaller (this may take a while)"
& $Python -m PyInstaller `
    --noconfirm `
    --clean `
    --onedir `
    --console `
    --name PureMaskSAM `
    --collect-all gradio `
    --collect-all gradio_client `
    --collect-all safehttpx `
    --collect-all groovy `
    --collect-all segment_anything `
    --hidden-import torch `
    --hidden-import torchvision `
    --hidden-import tkinter `
    app.py
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }
Show-Stage 94 "Copying checkpoint, launcher, and input files"

$DistCheckpointDir = Join-Path $AppRoot "dist\PureMaskSAM\checkpoints"
New-Item -ItemType Directory -Force -Path $DistCheckpointDir | Out-Null
Copy-Item -Force $Checkpoint (Join-Path $DistCheckpointDir "sam_vit_b_01ec64.pth")
Copy-Item -Force "start_puremask.bat" (Join-Path $AppRoot "dist\PureMaskSAM\start_puremask.bat")
New-Item -ItemType Directory -Force -Path (Join-Path $AppRoot "dist\PureMaskSAM\runs") | Out-Null
$DistInput = Join-Path $AppRoot "dist\PureMaskSAM\input\pure_raw"
New-Item -ItemType Directory -Force -Path $DistInput | Out-Null
$ProjectPureRaw = Join-Path $AppRoot "..\data\pure_raw"
if (Test-Path $ProjectPureRaw) {
    Copy-Item -Force (Join-Path $ProjectPureRaw "*.png") $DistInput
    Write-Host "Copied pure_raw images from $ProjectPureRaw"
}

Write-Host "Built: $AppRoot\dist\PureMaskSAM\PureMaskSAM.exe"
if (-not (Test-Path (Join-Path $AppRoot "dist\PureMaskSAM\PureMaskSAM.exe"))) {
    throw "Build reported success but PureMaskSAM.exe was not found. Check Windows Defender quarantine and build_windows.log."
}
Show-Stage 100 "Build complete: PureMaskSAM.exe created"
Write-Progress -Activity "PureMaskSAM Windows build" -Completed
} finally {
    if ($TranscriptStarted) {
        try { Stop-Transcript | Out-Null } catch { }
    }
}
