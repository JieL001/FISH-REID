param(
    [string]$EnvName = "cadl_cuda121"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
    throw "conda is not available in PATH. Open a Miniforge/Anaconda PowerShell prompt first."
}

conda run -n $EnvName python -c "import sys, torch; print('python:', sys.version.replace(chr(10), ' ')); print('torch:', torch.__version__); print('torch_cuda:', torch.version.cuda); print('cuda_available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
conda run -n $EnvName python -c "import cv2, numpy, sklearn, yacs; print('opencv:', cv2.__version__); print('numpy:', numpy.__version__); print('sklearn:', sklearn.__version__); print('yacs: ok')"
