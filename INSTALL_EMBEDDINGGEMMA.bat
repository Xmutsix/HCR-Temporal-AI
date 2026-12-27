@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo   EmbeddingGemma 2 - optional dependencies
echo ==========================================
python -c "import torch; print('Existing PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())" || goto :error
echo.
echo Installing Sentence Transformers image support.
echo Existing PyTorch/CUDA packages are not listed for upgrade.
python -m pip install "sentence-transformers[image]>=6.1.0" "transformers>=5.0.0" "huggingface_hub>=0.34.0"
if errorlevel 1 goto :error
echo.
python -c "import torch, sentence_transformers, transformers; print('PyTorch:',torch.__version__); print('Sentence Transformers:',sentence_transformers.__version__); print('Transformers:',transformers.__version__); print('CUDA:',torch.cuda.is_available())" || goto :error
echo.
echo Dependencies installed. Next run DOWNLOAD_EMBEDDINGGEMMA.bat
pause
exit /b 0
:error
echo.
echo Installation failed. Your existing PyTorch installation was not intentionally removed.
pause
exit /b 1
