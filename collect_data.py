import argparse
import os
import time
import cv2


def main():
    parser = argparse.ArgumentParser(description="Hands-free frame collector for YOLO-Pose racket training")
    parser.add_argument("--source", default="0", help="Camera index (0, 1...) or video URL")
    parser.add_argument("--count", type=int, default=200, help="Number of frames to capture")
    parser.add_argument("--interval", type=float, default=0.22, help="Seconds between saved frames")
    parser.add_argument("--fps", type=int, default=60, help="Requested camera FPS")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "raw_images")
    os.makedirs(out_dir, exist_ok=True)

    existing = [f for f in os.listdir(out_dir) if f.endswith(".jpg")]
    idx = len(existing)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera: {args.source}")

    # 4-second countdown so you can walk 1.5-2m away with your racket
    start_wait = time.perf_counter()
    countdown_secs = 4.0
    saved = 0
    last_save = 0.0

    print(f"Walk into frame! Capturing {args.count} images in {int(countdown_secs)}s...")
    print("Swing slowly & fast: forehand, backhand, high, low, close, far. Press [Q] to stop early.")

    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        elapsed = now - start_wait

        vis = frame.copy()
        if elapsed < countdown_secs:
            rem = int(math.ceil(countdown_secs - elapsed)) if "math" in globals() else int(countdown_secs - elapsed) + 1
            cv2.putText(vis, f"GET READY: {rem}", (160, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 220, 255), 4)
        else:
            if now - last_save >= args.interval:
                fname = os.path.join(out_dir, f"racket_{idx:04d}.jpg")
                cv2.imwrite(fname, frame)
                idx += 1
                saved += 1
                last_save = now
            cv2.putText(vis, f"CAPTURING: {saved}/{args.count}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 240, 100), 2)
            cv2.putText(vis, "Vary angle, height, depth, forehand & backhand", (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 100), 2)

        cv2.imshow("Racket Data Collector", vis)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done! Saved {saved} images to {out_dir}")


if __name__ == "__main__":
    main()
