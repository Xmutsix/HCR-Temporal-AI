@echo off
setlocal
cd /d "%~dp0"
title HCR-Temporal AI

echo ==========================================
echo       HCR-Temporal AI - Launcher
echo ==========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found in PATH.
    echo Install Python 3.10+ or add it to PATH.
    pause
    exit /b 1
)

echo [1/3] Checking Python and required libraries...
python -c "import sys, torch, cv2, numpy, yaml, pynput; print('Python:', sys.version.split()[0]); print('PyTorch:', torch.__version__); print('OpenCV:', cv2.__version__); print('NumPy:', numpy.__version__); print('pynput: OK'); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'not detected')"
if errorlevel 1 (
    echo.
    echo [ERROR] A required Python library could not be imported.
    echo See CHECK_ENV.bat and README.md.
    pause
    exit /b 1
)

echo.
echo [2/3] Checking ADB and the phone...
where adb >nul 2>nul
if errorlevel 1 (
    echo [ERROR] ADB was not found in PATH.
    echo Install Android Platform Tools and add the platform-tools folder to PATH.
    pause
    exit /b 1
)
adb get-state >nul 2>nul
if errorlevel 1 (
    echo [ERROR] No authorized Android device found.
    echo Connect your phone, enable USB debugging, accept the RSA prompt,
    echo then run: adb devices
    pause
    exit /b 1
)

echo.
echo [3/3] Starting HCR-Temporal AI...
echo.
echo Control is from your PC keyboard. Default hotkeys:
echo   F5  start/stop RECORDING  (your keys are sent to the phone + saved as demos)
echo   F6  legacy demo training\necho   F7  automatic game sessions (requires OCR setup)
echo   F9  start/stop AUTONOMOUS play
echo   F8  reset the current run
echo   F10 stop the process
echo.
echo NOTE: keyboard injection uses scrcpy. HCR auto-starts the scrcpy CONTROL server
echo       (config control.launch_scrcpy: true). You do NOT need to run the scrcpy app.
echo       Watch the GAME on your PHONE, not on the PC. Close any running scrcpy window.
echo.
echo Press Ctrl+C to stop.
echo.

python main.py --config config\default.yaml --no-dry-run

echo.
echo HCR-Temporal AI stopped. Exit code: %errorlevel%
pause
endlocal
