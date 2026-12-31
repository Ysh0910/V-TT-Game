import argparse
import asyncio
import json
import math
import os
import queue
import threading
import time

import cv2
import torch
import websockets
from ultralytics import YOLO

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_yolo.json")


class LowPassFilter:
    def __init__(self):
        self.y = None

    def filter(self, value: float, alpha: float) -> float:
        self.y = value if self.y is None else alpha * value + (1.0 - alpha) * self.y
        return self.y

    def reset(self):
        self.y = None


class OneEuroFilter:
    """High-responsiveness filter: steady when still, near-zero lag during fast swings."""

    def __init__(self, min_cutoff: float = 4.0, beta: float = 0.35, d_cutoff: float = 1.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.last_time = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: float, now: float) -> float:
        if self.last_time is None:
            self.last_time = now
            self.dx_filter.filter(0.0, 1.0)
            return self.x_filter.filter(x, 1.0)

        dt = max(now - self.last_time, 1e-4)
        self.last_time = now
        prev_x = self.x_filter.y if self.x_filter.y is not None else x
        dx = (x - prev_x) / dt
        edx = self.dx_filter.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x_filter.filter(x, self._alpha(cutoff, dt))

    def reset(self):
        self.x_filter.reset()
        self.dx_filter.reset()
        self.last_time = None


class CameraReader(threading.Thread):
    """Continuously drains camera buffer so inference always runs on the freshest frame."""

    def __init__(self, source, width: int, height: int, fps: int):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(source)
        # Don't force MJPG/DSHOW on virtual webcams (e.g. Camo Studio) unless supported
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera: {source}")

        self.lock = threading.Lock()
        self.latest_frame = None
        self.frame_id = 0
        self.running = True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.latest_frame = frame
                    self.frame_id += 1
            else:
                time.sleep(0.002)

    def get_latest(self, last_id: int):
        with self.lock:
            if self.latest_frame is None or self.frame_id == last_id:
                return None, last_id
            return self.latest_frame.copy(), self.frame_id

    def stop(self):
        self.running = False
        self.join(timeout=0.5)
        self.cap.release()


class WebSocketSender(threading.Thread):
    def __init__(self, url: str):
        super().__init__(daemon=True)
        self.url = url
        self.q: queue.Queue = queue.Queue(maxsize=1)
        self.connected = False
        self.running = True

    def send_latest(self, payload: dict):
        if not self.connected:
            return
        if self.q.full():
            try:
                self.q.get_nowait()
            except queue.Empty:
                pass
        try:
            self.q.put_nowait(json.dumps(payload))
        except queue.Full:
            pass

    def run(self):
        asyncio.run(self._loop())

    async def _loop(self):
        while self.running:
            try:
                async with websockets.connect(self.url, ping_interval=None) as ws:
                    self.connected = True
                    while self.running:
                        try:
                            msg = self.q.get(timeout=0.05)
                            await ws.send(msg)
                        except queue.Empty:
                            await asyncio.sleep(0.001)
            except Exception:
                self.connected = False
                await asyncio.sleep(0.4)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def load_cal() -> dict:
    defaults = {
        "center_x": 0.50,
        "center_y": 0.55,
        "left_edge_x": 0.22,
        "right_edge_x": 0.78,
    }
    if os.path.exists(CAL_FILE):
        try:
            with open(CAL_FILE, "r", encoding="utf-8") as f:
                defaults.update(json.load(f))
        except Exception:
            pass
    return defaults


def save_cal(cal: dict):
    with open(CAL_FILE, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=2)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_weights = os.path.join(base_dir, "runs", "racket_pose", "weights", "best.pt")

    parser = argparse.ArgumentParser(description="Low-Latency 60 FPS YOLOv8-Pose Racket Tracker")
    parser.add_argument("--weights", default=default_weights, help="Path to best.pt or best.onnx")
    parser.add_argument("--source", default="0", help="Camera index (0, 1...) or video URL")
    parser.add_argument("--url", default="ws://127.0.0.1:8765", help="Godot WebSocket URL")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=416, help="Inference size (416=fast, 640=accurate)")
    parser.add_argument("--no-preview", action="store_true", help="Disable OpenCV window for lowest latency")
    parser.add_argument("--list-cams", action="store_true", help="Scan camera indices 0-4 and exit")
    args = parser.parse_args()

    if args.list_cams:
        for idx in range(5):
            c = cv2.VideoCapture(idx)
            ok, fr = (c.read() if c.isOpened() else (False, None))
            if ok and fr is not None:
                print(f"Camera {idx}: OK ({fr.shape[1]}x{fr.shape[0]})")
            else:
                print(f"Camera {idx}: unavailable")
            c.release()
        return

    if not os.path.exists(args.weights):
        raise RuntimeError(f"Trained weights not found at {args.weights}. Run train_racket.py first.")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)

    source = int(args.source) if args.source.isdigit() else args.source
    cam = CameraReader(source, 640, 480, args.fps)
    cam.start()

    sender = WebSocketSender(args.url)
    sender.start()

    fx = OneEuroFilter(min_cutoff=4.0, beta=0.35)
    fy = OneEuroFilter(min_cutoff=4.0, beta=0.35)
    froll = OneEuroFilter(min_cutoff=3.5, beta=0.20)
    ffh = OneEuroFilter(min_cutoff=3.0, beta=0.10)

    cal = load_cal()
    cal_stage = 0
    cal_timer = 0.0

    last_frame_id = -1
    prev_xy = None
    prev_t = time.perf_counter()
    fps_counter, fps_timer, display_fps = 0, prev_t, 0

    print("Low-Latency YOLO Tracker running! [K] 3-Step Calibrate | [Q] Quit")

    try:
        while True:
            frame, last_frame_id = cam.get_latest(last_frame_id)
            if frame is None:
                time.sleep(0.001)
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            now = time.perf_counter()

            fps_counter += 1
            if now - fps_timer >= 1.0:
                display_fps = int(round(fps_counter / (now - fps_timer)))
                fps_counter = 0
                fps_timer = now

            results = model.predict(
                frame,
                imgsz=args.imgsz,
                device=device,
                conf=0.40,
                max_det=1,
                verbose=False,
            )

            status = "No racket detected"
            if results and results[0].keypoints is not None and len(results[0].keypoints.xy) > 0:
                kpts = results[0].keypoints.xy[0].cpu().numpy()
                if len(kpts) == 4:
                    handle, top, left, right = kpts[0], kpts[1], kpts[2], kpts[3]
                    blade_cx = float((top[0] + left[0] + right[0]) / 3.0) / w
                    blade_cy = float((top[1] + left[1] + right[1]) / 3.0) / h
                    blade_size = max(math.hypot(float(top[0] - handle[0]) / w, float(top[1] - handle[1]) / h), 0.03)

                    if cal_stage == 1 and now >= cal_timer:
                        cal["center_x"] = blade_cx
                        cal["center_y"] = blade_cy
                        cal_stage = 2
                        cal_timer = now + 3.0
                    elif cal_stage == 2 and now >= cal_timer:
                        cal["left_edge_x"] = blade_cx
                        cal_stage = 3
                        cal_timer = now + 3.0
                    elif cal_stage == 3 and now >= cal_timer:
                        cal["right_edge_x"] = blade_cx
                        save_cal(cal)
                        fx.reset(); fy.reset(); froll.reset()
                        cal_stage = 0
                        print("Saved 3-point calibration!")

                    span = cal["right_edge_x"] - cal["left_edge_x"]
                    if abs(span) > 0.05:
                        t_x = clamp((blade_cx - cal["left_edge_x"]) / span, 0.0, 1.0)
                        raw_x = t_x * 2.0 - 1.0
                    else:
                        raw_x = clamp((blade_cx - cal["center_x"]) / 0.30, -1.0, 1.0)

                    raw_y = clamp((cal["center_y"] - blade_cy) / 0.25, -1.0, 1.0)

                    # 2D handle-axis roll (radians): leaning paddle handle left/right
                    dx_ht = float(top[0] - handle[0])
                    dy_ht = float(-(top[1] - handle[1]))  # +Y is up
                    raw_roll = clamp(math.atan2(dx_ht, max(abs(dy_ht), 1e-3) if dy_ht < 0 else dy_ht), -1.1, 1.1)

                    x = fx.filter(raw_x, now)
                    y = fy.filter(raw_y, now)
                    roll = froll.filter(raw_roll, now)

                    lr_dx = float(right[0] - left[0])
                    forehand_raw = clamp((lr_dx / max(blade_size * w, 10.0) + 0.5), 0.0, 1.0)
                    forehand = ffh.filter(forehand_raw, now)

                    dt = max(now - prev_t, 1e-3)
                    vx = (x - prev_xy[0]) / dt if prev_xy else 0.0
                    vy = (y - prev_xy[1]) / dt if prev_xy else 0.0
                    prev_xy = (x, y)
                    prev_t = now

                    swing = clamp(math.hypot(vx, vy) / 3.5, 0.0, 2.5)
                    sender.send_latest({
                        "x": round(x, 4),
                        "y": round(y, 4),
                        "roll": round(roll, 4),
                        "forehand": round(forehand, 3),
                        "vy": round(vy, 3),
                        "swing": round(swing, 3),
                    })

                    if not args.no_preview:
                        for pt in (handle, top, left, right):
                            cv2.circle(frame, (int(pt[0]), int(pt[1])), 5, (0, 255, 255), -1)
                        cv2.line(frame, (int(handle[0]), int(handle[1])), (int(top[0]), int(top[1])), (0, 255, 0), 2)
                        status = f"X:{x:+.2f} Y:{y:+.2f} Roll:{math.degrees(roll):+.0f}deg | Swing:{swing:.2f}"
            else:
                prev_xy = None
                prev_t = now

            if not args.no_preview:
                if cal_stage > 0:
                    rem = max(0, int(math.ceil(cal_timer - now)))
                    names = {1: "HOLD CENTER", 2: "HOLD LEFT EDGE", 3: "HOLD RIGHT EDGE"}
                    cv2.putText(frame, f"{names[cal_stage]}: {rem}", (120, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 255), 3)

                ws_lbl = "WS: Connected" if sender.connected else "WS: Waiting..."
                cv2.putText(frame, f"FPS: {display_fps} | {ws_lbl}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 230, 120), 2)
                cv2.putText(frame, status, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 100), 2)
                cv2.putText(frame, "[K] 3-Step Calibrate  [Q] Quit", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
                cv2.imshow("YOLO Racket Tracker", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("k"):
                    cal_stage = 1
                    cal_timer = now + 3.0
                elif key == ord("q"):
                    break
    finally:
        sender.running = False
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
