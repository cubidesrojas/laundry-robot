"""
Run the trained model on a single image or a live webcam feed.

Usage:
    python inference.py --image path/to/photo.jpg
    python inference.py --webcam
"""

import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import models, transforms
from torch import nn

CLASS_NAMES = ["bedroom", "laundry_room"]
IMG_SIZE = 224
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "trained_model.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def load_model(model_path: Path, device):
    if not model_path.exists():
        raise SystemExit(f"No model found at {model_path}. Run train_model.py first.")

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_frame(model, frame_bgr, device):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(tensor)
        prob = torch.sigmoid(logit).item()

    label = CLASS_NAMES[1] if prob >= 0.5 else CLASS_NAMES[0]
    confidence = prob if prob >= 0.5 else 1 - prob
    return label, confidence


def run_on_image(model, image_path: Path, device):
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise SystemExit(f"Could not read image: {image_path}")
    label, confidence = predict_frame(model, frame, device)
    print(f"{image_path.name}: {label} ({confidence:.1%} confidence)")


def run_on_webcam(model, device):
    # CAP_DSHOW forces Windows' DirectShow backend, which gives correct BGR
    # color ordering on most laptop webcams (the default backend sometimes
    # returns channels swapped, showing a blue/orange tint).
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam.")

    print("Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        label, confidence = predict_frame(model, frame, device)
        text = f"{label.upper()} ({confidence:.1%})"
        color = (0, 220, 0) if label == "bedroom" else (0, 165, 255)

        font, font_scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], text_h + baseline + 30), (0, 0, 0), -1)
        cv2.putText(frame, text, (15, text_h + 15), font, font_scale, color, thickness)
        cv2.imshow("Room Classifier", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify a room as bedroom or laundry_room.")
    parser.add_argument("--image", type=Path, help="Path to a single image to classify.")
    parser.add_argument("--webcam", action="store_true", help="Run live classification from webcam.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model, device)

    if args.webcam:
        run_on_webcam(model, device)
    elif args.image:
        run_on_image(model, args.image, device)
    else:
        parser.error("Pass either --image PATH or --webcam.")
