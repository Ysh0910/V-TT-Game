# 60 FPS Computer Vision Table Tennis Controller

## Files
- `tracker.py`: MediaPipe Hands 3D tracker + One-Euro Filter + WebSocket client (`ws://127.0.0.1:8765`).
- `player_racket.gd`: Godot 4 `AnimatableBody3D` script receiving `(x, y, z, forehand, swing)`.
- `ball.gd`: Godot 4 `RigidBody3D` ball script with smash power, Magnus topspin curve, AI returns, and ping-pong SFX.
- `requirements.txt`: Python dependencies.

## Setup
```bash
cd cv_racket
pip install -r requirements.txt
python tracker.py
```

### Using your phone as a 60 FPS webcam
Pass the camera index (e.g. DroidCam / Iriun virtual webcam) or stream URL:
```bash
python tracker.py --source 1 --fps 60
```

## Controls in the Tracker Window
- **`C` or `Space`**: Lock onto your playing hand (ignores your other hand) and calibrate center `(X, Y)` + neutral depth (`Z`).
- **`1`**: Set Left Edge reach.
- **`2`**: Set Right Edge reach.
- **`U`**: Unlock hand (to switch between left/right hand).
- **`F`**: Flip forehand/backhand detection.
- **`Q`**: Quit tracker.

Calibration is automatically saved to `calibration.json` and reloaded on next launch.
