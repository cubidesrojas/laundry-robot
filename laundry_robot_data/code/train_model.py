"""
Train a bedroom-vs-laundry_room classifier using transfer learning on
MobileNetV2 (PyTorch / torchvision).

Usage:
    python train_model.py --epochs 15

Expects:
    images/bedroom/*.jpg
    images/laundry_room/*.jpg
"""

import argparse
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

CLASS_NAMES = ["bedroom", "laundry_room"]  # ImageFolder sorts alphabetically, this matches
IMG_SIZE = 224
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, val_tf


def build_dataloaders(data_dir: Path, batch_size: int, val_split: float, seed: int):
    images_dir = data_dir / "images"
    train_tf, val_tf = build_transforms()

    full_dataset = datasets.ImageFolder(images_dir, transform=train_tf)
    assert full_dataset.classes == CLASS_NAMES, (
        f"Expected class folders {CLASS_NAMES}, found {full_dataset.classes}"
    )

    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_dataset, [train_size, val_size], generator=generator)

    # validation should use the non-augmented transform
    val_set.dataset = datasets.ImageFolder(images_dir, transform=val_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)

    # weight the minority class higher so the loss can't be minimized by
    # just guessing the majority class every time
    train_labels = [full_dataset.samples[i][1] for i in train_set.indices]
    num_bedroom = train_labels.count(0)
    num_laundry = train_labels.count(1)
    pos_weight = torch.tensor([num_bedroom / num_laundry])
    print(f"Train class counts -> bedroom: {num_bedroom}, laundry_room: {num_laundry} "
          f"(pos_weight: {pos_weight.item():.2f})")

    return train_loader, val_loader, pos_weight


def build_model():
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    for param in model.parameters():
        param.requires_grad = False  # freeze the pretrained base

    # swap the final classifier layer for our own 1-output layer
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    return model


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    torch.set_grad_enabled(train)
    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        if train:
            optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train room classifier (PyTorch).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", type=Path, default=None,
        help="Path to a saved checkpoint (.pt) to continue training from, "
             "instead of starting from ImageNet weights only",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, pos_weight = build_dataloaders(
        args.data_dir, args.batch_size, args.val_split, args.seed
    )
    print(f"Training images: {len(train_loader.dataset)} | Validation images: {len(val_loader.dataset)}")

    model = build_model().to(device)
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed weights from {args.resume}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))

    print("\n=== Phase 1: training classifier head (base frozen) ===")
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        print(f"Epoch {epoch}/{args.epochs} - loss: {train_loss:.4f} acc: {train_acc:.2%} "
              f"- val_loss: {val_loss:.4f} val_acc: {val_acc:.2%}")

    if args.fine_tune_epochs > 0:
        print("\n=== Phase 2: fine-tuning last layers of MobileNetV2 ===")
        for param in model.features[-4:].parameters():
            param.requires_grad = True
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
        for epoch in range(1, args.fine_tune_epochs + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            print(f"Fine-tune epoch {epoch}/{args.fine_tune_epochs} - loss: {train_loss:.4f} acc: {train_acc:.2%} "
                  f"- val_loss: {val_loss:.4f} val_acc: {val_acc:.2%}")

    out_path = args.data_dir / "models" / "trained_model.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"\nModel saved to {out_path}")


if __name__ == "__main__":
    main()
