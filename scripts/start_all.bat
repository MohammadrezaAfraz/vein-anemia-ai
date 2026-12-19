@echo off
cd /d "%~dp0.."

echo Starting Vein & Anemia AI Backend...
start "backend" python scripts/start_backend.py

echo Waiting 3 seconds for backend to initialize...
timeout /t 3 >nul

echo Starting Vein & Anemia AI Frontend (Streamlit)...
start "frontend" python scripts/start_frontend.py

echo.
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:8501
echo.
pause