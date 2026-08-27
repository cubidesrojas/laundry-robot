"""
Quick diagnostic: recreates the same train/val split used by train_model.py
(same seed) and checks whether the trained model is actually distinguishing
the two rooms, or just guessing one class every time.
"""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

CLASS_NAMES = ["bedroom", "laundry_room"]
IMG_SIZE = 224
DATA_DIR = Path(__file__).resolve().parent.parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

full_dataset = datasets.ImageFolder(DATA_DIR / "images", transform=val_tf)
print(f"Class folders found: {full_dataset.classes}")
print(f"Total images: {len(full_dataset)}")

val_size = int(len(full_dataset) * 0.2)
train_size = len(full_dataset) - val_size
generator = torch.Generator().manual_seed(42)
train_set, val_set = random_split(full_dataset, [train_size, val_size], generator=generator)

val_labels = [full_dataset.samples[i][1] for i in val_set.indices]
train_labels = [full_dataset.samples[i][1] for i in train_set.indices]

print(f"\nTrain set: {train_labels.count(0)} bedroom, {train_labels.count(1)} laundry_room")
print(f"Val set:   {val_labels.count(0)} bedroom, {val_labels.count(1)} laundry_room")

majority_class = 0 if val_labels.count(0) >= val_labels.count(1) else 1
majority_baseline = max(val_labels.count(0), val_labels.count(1)) / len(val_labels)
print(f"\nIf a model always guessed '{CLASS_NAMES[majority_class]}', "
      f"it would score {majority_baseline:.2%} accuracy on this val set.")

model = models.mobilenet_v2(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, 1)
model.load_state_dict(torch.load(DATA_DIR / "models" / "trained_model.pt", map_location="cpu"))
model.eval()

val_loader = DataLoader(val_set, batch_size=8, shuffle=False)

pred_counts = {0: 0, 1: 0}
correct_by_class = {0: [0, 0], 1: [0, 0]}  # [correct, total]

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images)
        probs = torch.sigmoid(outputs).squeeze(1)
        preds = (probs >= 0.5).long()
        for p, l in zip(preds.tolist(), labels.tolist()):
            pred_counts[p] += 1
            correct_by_class[l][1] += 1
            if p == l:
                correct_by_class[l][0] += 1

print(f"\nModel's predictions on val set: "
      f"{pred_counts[0]}x bedroom, {pred_counts[1]}x laundry_room")

for cls_idx, name in enumerate(CLASS_NAMES):
    correct, total = correct_by_class[cls_idx]
    pct = correct / total if total else 0
    print(f"Accuracy on real {name} val images: {correct}/{total} ({pct:.1%})")
