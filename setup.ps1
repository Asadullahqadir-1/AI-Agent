# Junaya AI Platform - Complete Setup Script
Write-Host "🚀 Junaya AI Platform - Complete Installation Script" -ForegroundColor Green
Write-Host "BISMILLAH - Starting with the name of Allah" -ForegroundColor Yellow
Write-Host "=" * 70 -ForegroundColor Cyan

# Function to check if command exists
function Test-CommandExists {
    param($command)
    $exists = $null -ne (Get-Command $command -ErrorAction SilentlyContinue)
    return $exists
}

# Function to write colored output
function Write-Step {
    param($step, $message)
    Write-Host "[$step] " -NoNewline -ForegroundColor Yellow
    Write-Host $message -ForegroundColor White
}

# Function to execute command with error handling
function Invoke-SafeCommand {
    param($command, $description)
    Write-Step "EXEC" $description
    try {
        Invoke-Expression $command
        Write-Host "   ✅ Success" -ForegroundColor Green
        return $true
    }
    catch {
        Write-Host "   ❌ Failed: $($_.Exception.Message)" -ForegroundColor Red
        return $false
    }
}

# Check if Conda is available
Write-Step "CHECK" "Checking for Conda installation..."
$condaAvailable = Test-CommandExists "conda"

if (-not $condaAvailable) {
    Write-Host "   ❌ Conda not found in PATH" -ForegroundColor Red
    Write-Host "   Please install Miniconda or Anaconda first" -ForegroundColor Yellow
    Write-Host "   Download from: https://docs.conda.io/en/latest/miniconda.html" -ForegroundColor Cyan
    exit 1
}

# Get Conda info
Write-Step "INFO" "Conda version:"
conda --version

# Create Conda environment
$envName = "junaya_ai"
Write-Step "SETUP" "Creating Conda environment: $envName"

$createResult = Invoke-SafeCommand "conda create -n $envName python=3.9 -y" "Creating environment with Python 3.9"

if (-not $createResult) {
    Write-Host "   ❌ Failed to create Conda environment" -ForegroundColor Red
    exit 1
}

# Activate environment
Write-Step "ACTIVATE" "Activating Conda environment: $envName"
conda activate $envName

if ($LASTEXITCODE -ne 0) {
    Write-Host "   ❌ Failed to activate environment" -ForegroundColor Red
    exit 1
}

# Install packages via Conda (priority: conda-forge)
Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "📦 INSTALLING DEPENDENCIES" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

# List of packages to install via conda (conda-forge first)
$condaPackages = @(
    "python=3.9",
    "pip",
    "numpy",
    "requests",
    "psutil"
)

# List of packages to install via conda-forge
$condaForgePackages = @(
    "pyqt",
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "huggingface_hub",
    "accelerate"
)

Write-Step "CONDA" "Installing base packages via conda..."
foreach ($pkg in $condaPackages) {
    Invoke-SafeCommand "conda install $pkg -y" "Installing $pkg"
}

Write-Step "CONDA-FORGE" "Installing packages via conda-forge..."
foreach ($pkg in $condaForgePackages) {
    Invoke-SafeCommand "conda install -c conda-forge $pkg -y" "Installing $pkg from conda-forge"
}

# Install remaining packages via pip
Write-Step "PIP" "Installing remaining packages via pip..."
$pipPackages = @(
    "PyQt5",
    "safetensors",
    "tokenizers",
    "datasets",
    "protobuf"
)

foreach ($pkg in $pipPackages) {
    # Check if package is already installed via conda
    $isInstalled = python -c "import $($pkg.ToLower().Replace('-', '_'))" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Invoke-SafeCommand "pip install $pkg" "Installing $pkg via pip"
    } else {
        Write-Host "   ✅ $pkg already installed" -ForegroundColor Green
    }
}

# Verify installations
Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "🔍 VERIFYING INSTALLATIONS" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

$verificationPackages = @(
    @{Name = "PyQt5"; Import = "PyQt5"},
    @{Name = "torch"; Import = "torch"},
    @{Name = "transformers"; Import = "transformers"},
    @{Name = "psutil"; Import = "psutil"},
    @{Name = "huggingface_hub"; Import = "huggingface_hub"}
)

foreach ($pkg in $verificationPackages) {
    Write-Step "CHECK" "Verifying $($pkg.Name)..."
    $result = python -c "import $($pkg.Import); print('✅ $($pkg.Name) ' + getattr($($pkg.Import), '__version__', 'available'))" 2>$null
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   $result" -ForegroundColor Green
    } else {
        Write-Host "   ❌ $($pkg.Name) not properly installed" -ForegroundColor Red
    }
}

# Check CUDA availability
Write-Step "CHECK" "Checking CUDA availability..."
python -c "
import torch
print('   PyTorch version: ' + torch.__version__)
if torch.cuda.is_available():
    print('   ✅ CUDA is available')
    print('   CUDA version: ' + torch.version.cuda)
    print('   GPU devices: ' + str(torch.cuda.device_count()))
    for i in range(torch.cuda.device_count()):
        print('     - ' + torch.cuda.get_device_name(i))
else:
    print('   ℹ️  CUDA not available, using CPU')
"

# Download models
Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "🤖 DOWNLOADING AI MODELS" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

# Create models directory
$modelsDir = "models"
Write-Step "SETUP" "Creating models directory..."
if (-not (Test-Path $modelsDir)) {
    New-Item -ItemType Directory -Path $modelsDir -Force
    Write-Host "   ✅ Created directory: $modelsDir" -ForegroundColor Green
} else {
    Write-Host "   ✅ Directory already exists: $modelsDir" -ForegroundColor Green
}

# List of models to download
$models = @(
    @{Name = "DialoGPT-medium"; Path = "microsoft/DialoGPT-medium"},
    @{Name = "DialoGPT-large"; Path = "microsoft/DialoGPT-large"},
    @{Name = "BlenderBot-400M"; Path = "facebook/blenderbot-400M-distill"},
    @{Name = "GPT-2 Medium"; Path = "gpt2-medium"},
    @{Name = "GPT-2 Large"; Path = "gpt2-large"},
    @{Name = "DistilGPT-2"; Path = "distilgpt2"},
    @{Name = "Microsoft/DialoGPT-small"; Path = "microsoft/DialoGPT-small"}
)

# Download models function
function Download-Model {
    param($modelName, $modelPath)
    
    $localPath = "$modelsDir/$modelName"
    
    # Check if model already exists
    if (Test-Path $localPath) {
        $fileCount = (Get-ChildItem $localPath -Recurse -File).Count
        if ($fileCount -gt 0) {
            Write-Host "   ✅ $modelName already exists ($fileCount files)" -ForegroundColor Green
            return $true
        }
    }
    
    Write-Step "DOWNLOAD" "Downloading $modelName..."
    try {
        python -c "
import os
from huggingface_hub import snapshot_download
from pathlib import Path
import sys

model_path = '$modelPath'
local_path = Path('models') / '$modelName'

print(f'    Starting download: {model_path}')
try:
    snapshot_download(
        repo_id=model_path,
        local_dir=local_path,
        local_dir_use_symlinks=False,
        resume_download=True
    )
    print(f'    ✅ Successfully downloaded {model_path}')
except Exception as e:
    print(f'    ❌ Failed to download {model_path}: {str(e)}')
    sys.exit(1)
"
        if ($LASTEXITCODE -eq 0) {
            Write-Host "   ✅ $modelName downloaded successfully" -ForegroundColor Green
            return $true
        } else {
            Write-Host "   ❌ Failed to download $modelName" -ForegroundColor Red
            return $false
        }
    }
    catch {
        Write-Host "   ❌ Error downloading $modelName : $($_.Exception.Message)" -ForegroundColor Red
        return $false
    }
}

# Download all models
$successCount = 0
foreach ($model in $models) {
    if (Download-Model -modelName $model.Name -modelPath $model.Path) {
        $successCount++
    }
    Write-Host "   ---" -ForegroundColor Gray
}

# Final verification
Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "🎯 SETUP COMPLETE - SUMMARY" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Cyan

Write-Step "SUMMARY" "Environment: $envName"
Write-Step "SUMMARY" "Python version:"
python --version

Write-Step "SUMMARY" "Models downloaded: $successCount/$($models.Count)"

# Show models directory size
if (Test-Path $modelsDir) {
    $totalSize = [math]::Round((Get-ChildItem $modelsDir -Recurse | Measure-Object -Property Length -Sum).Sum / 1GB, 2)
    Write-Step "SUMMARY" "Total models size: $totalSize GB"
}

# Create activation script
$activationScript = @"
# Junaya AI Platform Activation Script
conda activate $envName
echo "🚀 Junaya AI Platform environment activated!"
echo "Run the application with: python junaya_desktop.py"
"@

$activationScript | Out-File -FilePath "activate_junaya.ps1" -Encoding UTF8

Write-Host "`n🎉 SETUP COMPLETED SUCCESSFULLY!" -ForegroundColor Green
Write-Host "`n📝 NEXT STEPS:" -ForegroundColor Yellow
Write-Host "   1. Activate the environment: conda activate $envName" -ForegroundColor White
Write-Host "   2. Run the application: python junaya_desktop.py" -ForegroundColor White
Write-Host "   3. Or use the activation script: .\activate_junaya.ps1" -ForegroundColor White
Write-Host "`n💡 TROUBLESHOOTING:" -ForegroundColor Cyan
Write-Host "   - If models failed to download, run the script again" -ForegroundColor White
Write-Host "   - Check internet connection for large downloads" -ForegroundColor White
Write-Host "   - Ensure sufficient disk space (models require ~10-20GB)" -ForegroundColor White

Write-Host "`n" + "=" * 70 -ForegroundColor Cyan
Write-Host "BISMILLAH - Installation completed with the name of Allah" -ForegroundColor Yellow