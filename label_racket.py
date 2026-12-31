import os
import random
import shutil
import cv2

KEYPOINTS = ["1. Handle Base", "2. Top Edge", "3. Left Edge", "4. Right Edge"]
COLORS = [(0, 255, 255), (0, 255, 0), (255, 100, 100), (100, 100, 255)]


def write_dataset_yaml(dataset_dir: str):
    yaml_path = os.path.join(dataset_dir, "dataset.yaml")
    content = (
        f"path: {dataset_dir.replace(os.sep, '/')}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "kpt_shape: [4, 3]\n"
        "flip_idx: [0, 1, 3, 2]\n\n"
        "names:\n"
        "  0: racket\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Wrote {yaml_path}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "dataset")
    raw_dir = os.path.join(dataset_dir, "raw_images")

    if not os.path.isdir(raw_dir):
        raise RuntimeError(f"Missing {raw_dir}. Run collect_data.py first.")

    for split in ("train", "val"):
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    write_dataset_yaml(dataset_dir)

    already_labeled = set()
    for split in ("train", "val"):
        for f in os.listdir(os.path.join(dataset_dir, "images", split)):
            already_labeled.add(f)

    images = sorted([f for f in os.listdir(raw_dir) if f.endswith(".jpg") and f not in already_labeled])
    if not images:
        print("All raw images are already labeled!")
        return

    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow("Label Racket (4 clicks)", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Label Racket (4 clicks)", on_mouse)

    print("Click 4 points in order: 1.Handle -> 2.Top -> 3.Left -> 4.Right")
    print("Controls: [R] Reset clicks | [Space] Skip blurry frame | [Q] Quit")

    i = 0
    while i < len(images):
        fname = images[i]
        img_path = os.path.join(raw_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            i += 1
            continue

        h, w = img.shape[:2]
        points.clear()

        while True:
            vis = img.copy()
            for idx, (px, py) in enumerate(points):
                cv2.circle(vis, (px, py), 5, COLORS[idx], -1)
                cv2.putText(vis, str(idx + 1), (px + 7, py - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[idx], 2)

            if len(points) < 4:
                prompt = f"[{i + 1}/{len(images)}] Click: {KEYPOINTS[len(points)]}"
            else:
                prompt = "Saved!"

            cv2.putText(vis, prompt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(vis, "[R] Reset  [Space] Skip  [Q] Quit", (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            cv2.imshow("Label Racket (4 clicks)", vis)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key == ord(" "):
                print(f"Skipped {fname}")
                i += 1
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return

            if len(points) == 4:
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                pad_x = max((max(xs) - min(xs)) * 0.15, 12.0)
                pad_y = max((max(ys) - min(ys)) * 0.15, 12.0)

                x1 = max(0.0, min(xs) - pad_x)
                y1 = max(0.0, min(ys) - pad_y)
                x2 = min(float(w), max(xs) + pad_x)
                y2 = min(float(h), max(ys) + pad_y)

                cx = ((x1 + x2) * 0.5) / w
                cy = ((y1 + y2) * 0.5) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                kpts_str = " ".join(f"{px / w:.6f} {py / h:.6f} 2" for (px, py) in points)
                label_line = f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpts_str}\n"

                split = "val" if random.random() < 0.15 else "train"
                shutil.copy2(img_path, os.path.join(dataset_dir, "images", split, fname))
                lbl_name = os.path.splitext(fname)[0] + ".txt"
                with open(os.path.join(dataset_dir, "labels", split, lbl_name), "w", encoding="utf-8") as f:
                    f.write(label_line)

                i += 1
                break

    cv2.destroyAllWindows()
    print("Finished labeling!")


if __name__ == "__main__":
    main()
