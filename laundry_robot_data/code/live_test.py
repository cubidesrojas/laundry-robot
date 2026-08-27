"""
Live-test the trained bedroom/laundry_room classifier using a phone camera
streamed over WiFi (e.g. the iPhone "IP Camera Lite" app).

Usage:
    python live_test.py --url http://192.168.1.23:8080/video
"""

import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image

from train_model import CLASS_NAMES, DEFAULT_DATA_DIR, build_model, build_transforms


def load_model(checkpoint_path: Path, device: torch.device):
    model = build_model()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(model, frame_bgr, transform, device):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(frame_rgb)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()

    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    confidence = prob if prob >= 0.5 else 1 - prob
    return label, confidence


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="Phone camera stream URL")
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_DATA_DIR / "models" / "trained_model.pt"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, device)
    _, val_tf = build_transforms()

    cap = cv2.VideoCapture(args.url)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open stream: {args.url}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        label, confidence = predict(model, frame, val_tf, device)
        cv2.putText(
            frame, f"{label} ({confidence:.0%})", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2,
        )
        cv2.imshow("Laundry Robot - Live Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
