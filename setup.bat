@echo off
REM One-time setup for SENRA (Phase 2). Requires Python 3.10+, Node 18+ and Ollama.
cd /d "%~dp0"

echo [1/5] Creating Python virtual environment...
if not exist backend\.venv python -m venv backend\.venv
call backend\.venv\Scripts\python -m pip install --upgrade pip
call backend\.venv\Scripts\python -m pip install -r backend\requirements.txt || goto :error

echo [2/5] Downloading the GoEmotions text-emotion model...
call backend\.venv\Scripts\python -c "from transformers import pipeline; pipeline('text-classification', model='SamLowe/roberta-base-go_emotions', top_k=None)" || goto :error

echo [3/5] Downloading the local speech-emotion model...
call backend\.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('superb/wav2vec2-base-superb-er')" || goto :error

echo [4/5] Pulling Gemma 3 4B into Ollama...
ollama pull gemma3:4b || goto :error

echo [5/5] Installing frontend dependencies...
cd frontend
call npm install || goto :error
cd ..

echo.
echo Setup complete. Run start.bat to launch SENRA.
exit /b 0

:error
echo.
echo Setup failed. See the messages above.
exit /b 1
