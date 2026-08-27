"""
Preview tool: shows what the random augmentation (rotate, flip, brightness)
will look like. This is NOT a required step - train_model.py applies these
same random tweaks live, automatically, every time it trains. Run this only
if you want to sanity-check what the model will actually "see".

Usage:
    python data_augmentation.py --room laundry_room --samples 6
"""

import argparse
from pathlib import Path

from PIL import Image
from torchvision import transforms

DATA_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

preview_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.3),
])


def preview_augmentations(room: str, samples: int):
    src_dir = DATA_DIR / "images" / room
    out_dir = DATA_DIR / "augmented_images" / room
    out_dir.mkdir(parents=True, exist_ok=True)

    images = [p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not images:
        print(f"No images found in {src_dir}. Run extract_frames.py first.")
        return

    example = images[0]
    img = Image.open(example)

    for i in range(samples):
        augmented = preview_transform(img)
        out_path = out_dir / f"preview_{example.stem}_{i}.jpg"
        augmented.save(out_path)

    print(f"Saved {samples} preview images to {out_dir}")
    print("Take a look - that's the kind of variation train_model.py generates automatically.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview random augmentations on one image.")
    parser.add_argument(
        "--room",
        required=True,
        choices=["bedroom", "laundry_room"],
        help="Which room's images to preview.",
    )
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    preview_augmentations(args.room, args.samples)
