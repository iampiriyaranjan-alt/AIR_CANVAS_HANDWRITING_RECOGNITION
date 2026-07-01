@echo off
echo ============================================================
echo  Air Canvas - Installing dependencies (no virtual env)
echo ============================================================
echo.

python --version >nul 2>&1
IF ERRORLEVEL 1 (
    echo [ERROR] Python not found. Please install Python 3.11+ from python.org
    pause
    exit /b 1
)

echo [1/4] Upgrading pip...
python -m pip install --upgrade pip

echo [2/4] Installing OpenCV...
python -m pip install opencv-python

echo [3/4] Installing MediaPipe...
python -m pip install mediapipe

echo [4/4] Installing EasyOCR + NumPy + Pillow...
python -m pip install easyocr numpy Pillow

echo.
echo ============================================================
echo  All dependencies installed successfully!
echo  Run the app with:   python app.py
echo ============================================================
pause
