@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo       Download EmbeddingGemma 2
echo ==========================================
python -c "import huggingface_hub" 2>nul
if errorlevel 1 (
  echo Missing dependencies. Run INSTALL_EMBEDDINGGEMMA.bat first.
  pause
  exit /b 1
)
python tools\download_embeddinggemma.py
if errorlevel 1 (
  echo.
  echo Download failed or was interrupted. Run this file again to resume.
  pause
  exit /b 1
)
echo.
echo Model downloaded. Start the editor with RUN_VISION_EDITOR.bat
pause
