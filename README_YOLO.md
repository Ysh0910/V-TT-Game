# Custom YOLOv8-Pose Racket Tracker (Local RTX 3050 Training + 60 FPS Inference)

## 1. Install Dependencies (with CUDA for RTX 3050)
```powershell
cd c:\Users\yash5\Desktop\Coding\html\cv_racket
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_yolo.txt
```

## 2. Collect Swing Images (Hands-Free Countdown)
Stand 1.5–2 m back with your real racket and move through forehand, backhand, high, low, and close/far angles:
```powershell
python collect_data.py --count 200 --fps 60
```

## 3. Label 4 Racket Keypoints Locally
Click **1. Handle Base → 2. Top Edge → 3. Left Edge → 4. Right Edge** on each frame (`Space` skips blurry frames, `R` resets clicks):
```powershell
python label_racket.py
```

## 4. Train `yolov8n-pose` on Your RTX 3050
```powershell
python train_racket.py
```

## 5. Run the 60+ FPS Tracker with Godot
Start your Godot scene (`player_racket.gd` + `ball.gd`) and run:
```powershell
python tracker_yolo.py --fps 60
```
- Press **`K`** to start the **Hands-Free 3-Step Countdown Calibration** (`Center → Left Edge → Right Edge`, 3 seconds each).
