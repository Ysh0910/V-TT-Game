import os
import torch
from ultralytics import YOLO


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(base_dir, "dataset", "dataset.yaml")
    if not os.path.exists(yaml_path):
        raise RuntimeError(f"Missing {yaml_path}. Run label_racket.py first.")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training YOLOv8n-pose on device={device} ({torch.cuda.get_device_name(0) if device == 0 else 'CPU'})")

    model = YOLO("yolov8n-pose.pt")
    model.train(
        data=yaml_path,
        epochs=80,
        imgsz=640,
        batch=8 if device == 0 else 4,  # Tuned for RTX 3050 4GB VRAM
        device=device,
        amp=True,
        workers=4,
        project=os.path.join(base_dir, "runs"),
        name="racket_pose",
        exist_ok=True,
    )

    best_pt = os.path.join(base_dir, "runs", "racket_pose", "weights", "best.pt")
    print(f"\nTraining complete! Best weights: {best_pt}")


if __name__ == "__main__":
    main()
