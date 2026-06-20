@echo off
title Inertial Ghost — Demo Launcher (Unity Bridge)
color 0B
cls
echo.
echo  =====================================================
echo    INERTIAL GHOST  |  Unity-Bridge Refactor
echo  =====================================================
echo.
echo  [1/2] Starting mission control dashboard (Streamlit)...
start "Mission Control — Inertial Ghost" cmd /k "streamlit run src/visualizer/dashboard.py && pause"
timeout /t 5 /nobreak >nul

echo.
echo  [2/2] Launching real-time simulation bridge...
echo  NOTE: Make sure your Unity scene is running with GhostController.cs!
echo.
python showcase/demo_simulator.py

if %errorlevel% neq 0 (
    color 0C
    echo.
    echo  ERROR: demo_simulator.py failed.
    echo  Check that Python is installed and all dependencies are present.
    pause & exit /b 1
)

echo.
echo  =====================================================
echo   Demo Phase Complete.
echo   Check Streamlit (http://localhost:8501) for metrics.
echo   Check Unity for the 3D high-fidelity visualization.
echo  =====================================================
echo.
echo  Press any key to exit.
pause >nul

