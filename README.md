# V-TT-Game — Virtual Table Tennis (Godot 4 + Computer Vision)

A virtual table tennis prototype built with **Godot 4** (`godot_project/`) and a **Python Computer Vision** controller (`tracker_yolo.py` / `tracker.py`) that streams real-time racket tracking over WebSockets (`ws://127.0.0.1:8765`) to play against an AI opponent.

---

## Repository Structure
- `godot_project/` — Complete Godot 4 project (`project.godot`, `main.tscn`, `player_racket.gd`, `ai_racket.gd`, `ball.gd`).
- `tracker_yolo.py` — Low-latency **YOLOv8n-Pose** racket tracker (4 keypoints: handle, top, left, right) + One-Euro Filter + 2D handle roll.
- `runs/racket_pose/weights/best.pt` — Pre-trained custom YOLOv8n-Pose racket model.
- `tracker.py` — Alternative **MediaPipe Hands** tracker (CPU-friendly, no custom training required).
- `collect_data.py`, `label_racket.py`, `train_racket.py` — Local dataset capture, 4-click keypoint labeler, and training pipeline.

---

## Current Challenges & Limitations

While the core Godot rally physics, AI opponent, and CV-to-Godot WebSocket pipeline work end-to-end, single-camera CV tracking currently faces these physical limits:

1. **End-to-End Latency (~80–150 ms):** Webcam/virtual-cam capture (30–60 FPS) + USB buffering + model inference + smoothing introduces noticeable delay during fast table tennis rallies.
2. **Coplanar 4-Point Ambiguity (3D Tilt):** The 4 tracked keypoints (`handle`, `top`, `left`, `right`) lie on a single 2D plane. From one camera 1.5–2 m away, subtle forward/back pitch tilts (10°–15° for topspin/chop) only change the 2D projection by a few pixels, which gets drowned out by keypoint jitter.
3. **Motion Blur & Lighting Sensitivity:** Fast smashes blur the paddle at 30 FPS, and a custom YOLO model trained on a small dataset is sensitive to different room lighting and backgrounds without thousands of labeled frames.

**Planned Next Step (Hardware Hybrid):** Pair a tiny **IMU sensor** on the racket handle (e.g., ESP32 + MPU6050/BNO085) for <5 ms 3D tilt, twist, and smash power, while using the camera/MediaPipe strictly for drift-free `(X, Y)` positioning.

---

## How to Clone, Set Up Godot & Play

### 1. Clone the Repository
```powershell
git clone https://github.com/Ysh0910/V-TT-Game.git
cd V-TT-Game
```

### 2. Open & Run in Godot 4
1. Open **Godot 4** (4.2+ recommended).
2. Click **Import** → browse to `V-TT-Game/godot_project/project.godot` → **Import & Edit**.
3. Press **F5** (Play) to start the scene (`CV WebSocket server listening on port 8765` will appear in Godot's Output panel).

### 3. Install Python Dependencies
**For the YOLOv8-Pose tracker (`tracker_yolo.py`):**
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_yolo.txt
```
*(Or for CPU-only MediaPipe hand tracking via `tracker.py`: `pip install -r requirements.txt`)*

### 4. Start the Tracker & Calibrate
Run the YOLO racket tracker (use `--source 0` for laptop webcam, or `--list-cams` to find a phone/USB camera index):
```powershell
python tracker_yolo.py --source 0 --fps 30 --imgsz 416
```
- You should see **`WS: Connected`** in the tracker window and **`Python CV tracker connected!`** in Godot.
- Stand 1.5–2 m in front of the camera, press **`K`** to run the **Hands-Free 3-Step Countdown Calibration** (`Center → Left Edge → Right Edge`), and rally against the AI!
- Press **`Space` / `Enter`** in Godot anytime to serve a new ball, and **`Q`** in the tracker window to quit.
