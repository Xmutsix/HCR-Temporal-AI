@echo off
setlocal
cd /d "%~dp0"
title HCR-Temporal AI - Environment Check
echo Checking global Python installation...
where python
python --version
echo.
python -c "import torch, torchvision, cv2, numpy, yaml, PIL, pynput; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('opencv:', cv2.__version__); print('numpy:', numpy.__version__); print('PyYAML: OK'); print('Pillow:', PIL.__version__); print('pynput: OK'); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
echo.
where adb
adb devices
echo.
where scrcpy
if errorlevel 1 echo [INFO] scrcpy not in PATH; scrcpy-server must be configured or located manually.
echo.
pause
endlocal
