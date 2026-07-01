# ✍️ Air Canvas – Live Handwriting Recognition

Write letters and words **in the air** with your index finger.
The app tracks your finger via webcam, draws your strokes on a virtual canvas,
and recognises your handwriting **live** – text appears right on screen as you write.

---

## 📁 Project Structure

```
air_canvas/
├── app.py                  ← Main entry point (run this)
├── hand_tracker.py         ← MediaPipe hand detection & gesture classification
├── canvas.py               ← Virtual drawing canvas
├── gesture_controller.py   ← Debounces gesture transitions
├── recognizer.py           ← EasyOCR handwriting-to-text
├── ui.py                   ← HUD / overlay renderer
├── utils.py                ← Shared helpers
├── requirements.txt        ← Pip dependencies
├── install.bat             ← Windows one-click installer
├── install.sh              ← Linux/macOS one-click installer
└── README.md               ← This file
```

---

## ⚡ Quick Setup (NO virtual environment needed)

### Windows

1. Install **Python 3.11+** from https://python.org  
   ✔ Tick **"Add Python to PATH"** during install.

2. Double-click **`install.bat`**  
   *(or open CMD and run it)*

3. Launch the app:
   ```cmd
   python app.py
   ```

### macOS / Linux

```bash
chmod +x install.sh
./install.sh
python3 app.py
```

### Manual install (any OS)

```bash
pip install opencv-python mediapipe easyocr numpy Pillow
python app.py
```

> **First run**: EasyOCR downloads its model (~100 MB) automatically. This only happens once.

---

## 🖐 Gesture Controls

| Gesture | Action |
|---|---|
| ☝️ Index finger UP only | **Draw mode** – finger path is drawn |
| ✌️ Index + Middle fingers UP | **Pause** – lifts pen from canvas |
| 🖐 Open palm (4 fingers UP) | **Clear** – wipes the canvas |
| 🤏 Pinch (thumb + index close) | **Recognise** – runs OCR on current drawing |

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `Q` / `ESC` | Quit |
| `S` | Save drawing as PNG |
| `C` | Clear canvas |
| `R` | Force OCR recognition now |
| `+` / `=` | Increase brush size |
| `-` | Decrease brush size |
| `1` | Red brush |
| `2` | Green brush |
| `3` | Blue brush |
| `4` | Yellow brush |
| `5` | Magenta brush |

---

## 💡 How Live Text Recognition Works

- While you draw with your index finger, OCR runs in a **background thread every ~0.8 seconds**.
- The recognised text appears **in large green letters** in the middle of the screen — **no separate panel, no extra screen**.
- The text updates automatically as you add more strokes.
- You never need to stop writing to see the result.

---

## 🛠 Command-Line Options

```
python app.py --camera 0       # webcam index (0 = default)
python app.py --width 1280 --height 720
python app.py --no-recognition  # disable OCR (pure drawing mode, faster)
```

---

## 🔧 Tips for Best Recognition

1. Write **large** – use most of the frame height.
2. Write at a **moderate pace** – very fast strokes cause blur.
3. Use **good lighting** so your hand is clearly visible.
4. Leave a small gap between letters.
5. After finishing a word, raise two fingers (Pause) so OCR gets a clean shot.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `opencv-python` | Webcam capture & image processing |
| `mediapipe` | Real-time hand landmark detection |
| `easyocr` | Deep-learning OCR engine |
| `numpy` | Array operations |
| `Pillow` | Image utilities |

---

## ❓ Troubleshooting

**Camera not found**  
→ Try `python app.py --camera 1` (or 2, 3…)

**Low FPS**  
→ Run with `--no-recognition` to disable OCR, or reduce resolution:
`python app.py --width 640 --height 480`

**OCR not accurate**  
→ Write larger, slower, and with better contrast between hand and background.

**MediaPipe error on Apple Silicon**  
→ `pip install mediapipe-silicon` instead.
