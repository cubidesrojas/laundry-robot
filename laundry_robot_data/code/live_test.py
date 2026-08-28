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

        # Shrink very large phone-camera frames down to a manageable, consistent
        # display size so the overlay text below is never tiny/off-screen.
        display_width = 800
        scale = display_width / frame.shape[1]
        frame = cv2.resize(frame, (display_width, int(frame.shape[0] * scale)))

        label, confidence = predict(model, frame, val_tf, device)
        text = f"{label.upper()} ({confidence:.0%})"
        color = (0, 220, 0) if label == "bedroom" else (0, 165, 255)

        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # solid banner across the top so the text is always readable regardless
        # of what's behind it in the camera feed
        cv2.rectangle(frame, (0, 0), (frame.shape[1], text_h + baseline + 30), (0, 0, 0), -1)
        cv2.putText(
            frame, text, (15, text_h + 15),
            font, font_scale, color, thickness,
        )
        cv2.imshow("Laundry Robot - Live Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
