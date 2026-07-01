#!/usr/bin/env bash
echo "============================================================"
echo " Air Canvas - Installing dependencies (no virtual env)"
echo "============================================================"

set -e

python3 -m pip install --upgrade pip
python3 -m pip install opencv-python mediapipe easyocr numpy Pillow

echo ""
echo "============================================================"
echo " All done! Run the app with:  python3 app.py"
echo "============================================================"
