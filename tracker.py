import argparse
import asyncio
import json
import math
import os
import queue
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import websockets

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")


class LowPassFilter:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.y = None

    def filter(self, value: float, alpha: float) -> float:
        self.alpha = alpha
        if self.y is None:
            self.y = value
        else:
            self.y = alpha * value + (1.0 - alpha) * self.y
        return self.y

    def reset(self):
        self.y = None


class OneEuroFilter:
    """Smooths jitter when still while keeping fast smashes nearly lag-free."""

    def __init__(self, min_cutoff: float = 1.8, beta: float = 0.08, d_cutoff: float = 1.0):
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


class WebSocketSender(threading.Thread):
    """Background WebSocket client that auto-reconnects to Godot on ws://127.0.0.1:8765."""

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
                            await asyncio.sleep(0.002)
            except Exception:
                self.connected = False
                await asyncio.sleep(0.5)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def load_calibration() -> dict:
    defaults = {
        "locked_hand": None,
        "center_x": 0.50,
        "center_y": 0.55,
        "neutral_hand_size": 0.14,
        "left_edge_x": 0.22,
        "right_edge_x": 0.78,
        "flip_forehand": 1.0,
    }
    if os.path.exists(CAL_FILE):
        try:
            with open(CAL_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            defaults.update(saved)
            print(f"Loaded calibration from {CAL_FILE}")
        except Exception as e:
            print(f"Could not load calibration: {e}")
    return defaults


def save_calibration(cal: dict):
    try:
        with open(CAL_FILE, "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2)
    except Exception as e:
        print(f"Could not save calibration: {e}")


def pick_playing_hand(res, locked_hand: str | None):
    """Return (hand_landmarks, handedness_label) for the locked hand, ignoring the other hand."""
    if not res.multi_hand_landmarks or not res.multi_handedness:
        return None, None

    candidates = []
    for lm_list, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
        label = hd.classification[0].label  # "Left" or "Right"
        candidates.append((lm_list, label))

    if locked_hand is not None:
        for lm_list, label in candidates:
            if label == locked_hand:
                return lm_list, label
        return None, None  # Locked hand not in frame -> ignore other hand completely

    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description="60 FPS MediaPipe 3D Table Tennis Racket Tracker")
    parser.add_argument("--source", default="0", help="Camera index (0, 1...) or video/DroidCam/RTSP URL")
    parser.add_argument("--url", default="ws://127.0.0.1:8765", help="Godot WebSocket URL")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera FPS")
    parser.add_argument("--width", type=int, default=640, help="Requested camera width")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source: {args.source}")

    sender = WebSocketSender(args.url)
    sender.start()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,  # Detect both so we can lock onto ONLY your playing hand
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.55,
    )

    fx = OneEuroFilter(min_cutoff=2.0, beta=0.10)
    fy = OneEuroFilter(min_cutoff=2.0, beta=0.10)
    fz = OneEuroFilter(min_cutoff=1.4, beta=0.06)
    ffh = OneEuroFilter(min_cutoff=2.5, beta=0.05)

    cal = load_calibration()
    prev_pos = None
    prev_t = time.perf_counter()
    fps_counter = 0
    fps_timer = prev_t
    display_fps = 0

    print("Tracker running!")
    print("  [C / Space] Lock playing hand + set Center & Depth")
    print("  [1]         Set Left Edge")
    print("  [2]         Set Right Edge")
    print("  [U]         Unlock hand (to switch hands)")
    print("  [F]         Flip Forehand / Backhand")
    print("  [Q]         Quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        now = time.perf_counter()
        fps_counter += 1
        if now - fps_timer >= 1.0:
            display_fps = int(round(fps_counter / (now - fps_timer)))
            fps_counter = 0
            fps_timer = now

        hand_lm, hand_label = pick_playing_hand(res, cal["locked_hand"])
        status_text = "Locked hand not visible" if cal["locked_hand"] else "No hand detected"
        key = cv2.waitKey(1) & 0xFF

        if hand_lm is not None:
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
            lm = hand_lm.landmark

            wrist = lm[0]
            index_mcp = lm[5]
            middle_mcp = lm[9]
            pinky_mcp = lm[17]

            palm_x = (wrist.x + index_mcp.x + pinky_mcp.x) / 3.0
            palm_y = (wrist.y + index_mcp.y + pinky_mcp.y) / 3.0
            hand_size = max(math.hypot(middle_mcp.x - wrist.x, middle_mcp.y - wrist.y), 0.03)

            # Calibration shortcuts
            if key in (ord("c"), ord(" ")):
                cal["locked_hand"] = hand_label
                cal["center_x"] = palm_x
                cal["center_y"] = palm_y
                cal["neutral_hand_size"] = hand_size
                fx.reset()
                fy.reset()
                fz.reset()
                save_calibration(cal)
                print(f"Locked '{hand_label}' hand & calibrated center=({palm_x:.2f}, {palm_y:.2f}), size={hand_size:.3f}")
            elif key == ord("1"):
                cal["left_edge_x"] = palm_x
                save_calibration(cal)
                print(f"Calibrated Left Edge X={palm_x:.3f}")
            elif key == ord("2"):
                cal["right_edge_x"] = palm_x
                save_calibration(cal)
                print(f"Calibrated Right Edge X={palm_x:.3f}")

            # Map palm_x cleanly between [left_edge_x .. right_edge_x] -> [-1.0 .. +1.0]
            span = cal["right_edge_x"] - cal["left_edge_x"]
            if abs(span) > 0.05:
                t_x = clamp((palm_x - cal["left_edge_x"]) / span, 0.0, 1.0)
                raw_x = t_x * 2.0 - 1.0
            else:
                raw_x = clamp((palm_x - cal["center_x"]) / 0.30, -1.0, 1.0)

            raw_y = clamp((cal["center_y"] - palm_y) / 0.25, -1.0, 1.0)
            depth_ratio = (hand_size - cal["neutral_hand_size"]) / max(cal["neutral_hand_size"], 0.05)
            raw_z = clamp(-depth_ratio * 1.4, -1.0, 0.3)

            x = fx.filter(raw_x, now)
            y = fy.filter(raw_y, now)
            z = fz.filter(raw_z, now)

            # Palm normal Z -> Forehand (1.0) vs Backhand (0.0)
            v1 = np.array([index_mcp.x - wrist.x, index_mcp.y - wrist.y, index_mcp.z - wrist.z])
            v2 = np.array([pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y, pinky_mcp.z - wrist.z])
            normal = np.cross(v1, v2)
            norm_len = np.linalg.norm(normal)
            if norm_len > 1e-5:
                normal /= norm_len

            forehand_raw = clamp((normal[2] * cal["flip_forehand"] + 0.25) / 0.50, 0.0, 1.0)
            forehand = ffh.filter(forehand_raw, now)

            dt = max(now - prev_t, 1e-3)
            vx, vy, vz = 0.0, 0.0, 0.0
            if prev_pos is not None:
                vx = (x - prev_pos[0]) / dt
                vy = (y - prev_pos[1]) / dt
                vz = (z - prev_pos[2]) / dt
            prev_pos = (x, y, z)
            prev_t = now

            swing = clamp(math.sqrt(vx * vx + vy * vy + vz * vz) / 4.0, 0.0, 2.5)

            sender.send_latest({
                "x": round(x, 4),
                "y": round(y, 4),
                "z": round(z, 4),
                "forehand": round(forehand, 3),
                "vy": round(vy, 3),
                "swing": round(swing, 3),
            })

            stance_lbl = "FOREHAND" if forehand >= 0.5 else "BACKHAND"
            status_text = f"X:{x:+.2f} Y:{y:+.2f} Z:{z:+.2f} | {stance_lbl} | Swing:{swing:.2f}"
        else:
            prev_pos = None
            prev_t = now

        if key == ord("u"):
            cal["locked_hand"] = None
            save_calibration(cal)
            print("Hand unlocked. Press [C] with your playing hand to lock again.")
        elif key == ord("f"):
            cal["flip_forehand"] *= -1.0
            save_calibration(cal)
            print("Flipped forehand/backhand handedness")
        elif key == ord("q"):
            break

        ws_lbl = "WS: Connected" if sender.connected else "WS: Waiting for Godot..."
        ws_col = (80, 230, 120) if sender.connected else (80, 140, 255)
        lock_lbl = f"Hand: {cal['locked_hand']}" if cal["locked_hand"] else "Hand: UNLOCKED (press C)"
        cal_lbl = f"L:{cal['left_edge_x']:.2f} C:{cal['center_x']:.2f} R:{cal['right_edge_x']:.2f}"

        cv2.putText(frame, f"FPS: {display_fps} | {ws_lbl} | {lock_lbl}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ws_col, 2)
        cv2.putText(frame, status_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 220, 100), 2)
        cv2.putText(frame, cal_lbl, (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)
        cv2.putText(frame, "[C/Space] Lock+Center  [1] Left  [2] Right  [U] Unlock  [F] Flip  [Q] Quit", (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1)

        cv2.imshow("TT CV Racket Tracker", frame)

    sender.running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
