"""
Train a bedroom-vs-laundry_room classifier using transfer learning on
MobileNetV2 (PyTorch / torchvision).

Usage:
    python train_model.py --epochs 15
    python train_model.py --k-folds 5   # cross-validate, then train final model on all data

Expects:
    images/bedroom/*.jpg
    images/laundry_room/*.jpg
"""

import argparse
import random
import statistics
from pathlib import Path

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

CLASS_NAMES = ["bedroom", "laundry_room"]  # ImageFolder sorts alphabetically, this matches
IMG_SIZE = 224
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms():
    train_tf = transforms.Compose([
        # random zoom/crop - simulates the camera seeing the room from different
        # distances/framings (helps with the angle-sensitivity we saw live-testing)
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        # randomly blacks out a patch - simulates a person/object partially
        # blocking the camera's view of the room
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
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


def train_on_loaders(train_loader, val_loader, pos_weight, device, epochs, fine_tune_epochs,
                      resume_from=None, log_prefix=""):
    """Runs the two-phase (frozen head, then fine-tune) training loop.
    val_loader may be None - if so, no validation metrics are printed/returned."""
    model = build_model().to(device)
    if resume_from:
        model.load_state_dict(torch.load(resume_from, map_location=device))
        print(f"Resumed weights from {resume_from}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    last_val_acc = None

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        msg = f"{log_prefix}Epoch {epoch}/{epochs} - loss: {train_loss:.4f} acc: {train_acc:.2%}"
        if val_loader is not None:
            val_loss, last_val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
            msg += f" - val_loss: {val_loss:.4f} val_acc: {last_val_acc:.2%}"
        print(msg)

    if fine_tune_epochs > 0:
        for param in model.features[-4:].parameters():
            param.requires_grad = True
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
        for epoch in range(1, fine_tune_epochs + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            msg = f"{log_prefix}Fine-tune epoch {epoch}/{fine_tune_epochs} - loss: {train_loss:.4f} acc: {train_acc:.2%}"
            if val_loader is not None:
                val_loss, last_val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
                msg += f" - val_loss: {val_loss:.4f} val_acc: {last_val_acc:.2%}"
            print(msg)

    return model, last_val_acc


def stratified_kfold_indices(labels, k, seed):
    """Splits sample indices into k folds, keeping each class's proportion
    roughly equal in every fold (so no fold ends up laundry-heavy by luck)."""
    rng = random.Random(seed)
    class_to_indices = {}
    for idx, label in enumerate(labels):
        class_to_indices.setdefault(label, []).append(idx)
    for indices in class_to_indices.values():
        rng.shuffle(indices)

    folds = [[] for _ in range(k)]
    for indices in class_to_indices.values():
        for i, idx in enumerate(indices):
            folds[i % k].append(idx)
    return folds


def run_kfold_cv(data_dir, k, batch_size, epochs, fine_tune_epochs, seed, device):
    images_dir = data_dir / "images"
    train_tf, val_tf = build_transforms()
    train_ds = datasets.ImageFolder(images_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(images_dir, transform=val_tf)
    labels = [s[1] for s in train_ds.samples]
    print(f"Total images: {len(labels)} (bedroom: {labels.count(0)}, laundry_room: {labels.count(1)})")

    folds = stratified_kfold_indices(labels, k, seed)
    fold_accs = []

    for fold in range(k):
        val_idx = folds[fold]
        train_idx = [i for f in range(k) if f != fold for i in folds[f]]

        train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=batch_size, shuffle=False)

        fold_labels = [labels[i] for i in train_idx]
        pos_weight = torch.tensor([fold_labels.count(0) / fold_labels.count(1)])

        print(f"\n--- Fold {fold + 1}/{k} "
              f"(train: {len(train_idx)} images, val: {len(val_idx)} images) ---")
        _, val_acc = train_on_loaders(
            train_loader, val_loader, pos_weight, device, epochs, fine_tune_epochs,
            log_prefix=f"[fold {fold + 1}] ",
        )
        fold_accs.append(val_acc)

    mean_acc = statistics.mean(fold_accs)
    std_acc = statistics.pstdev(fold_accs) if len(fold_accs) > 1 else 0.0
    print(f"\n=== Cross-validation result: {mean_acc:.2%} average val accuracy "
          f"(+/- {std_acc:.2%} across {k} folds) ===")

    print("\nTraining final model on ALL data (no held-out set) for actual deployment...")
    all_idx = list(range(len(labels)))
    full_train_loader = DataLoader(Subset(train_ds, all_idx), batch_size=batch_size, shuffle=True)
    pos_weight = torch.tensor([labels.count(0) / labels.count(1)])
    model, _ = train_on_loaders(full_train_loader, None, pos_weight, device, epochs, fine_tune_epochs)
    return model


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
    parser.add_argument(
        "--k-folds", type=int, default=1,
        help="If >1, run k-fold cross-validation to get a reliable accuracy estimate, "
             "then train the final model on all the data for deployment.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.k_folds > 1:
        model = run_kfold_cv(
            args.data_dir, args.k_folds, args.batch_size,
            args.epochs, args.fine_tune_epochs, args.seed, device,
        )
    else:
        train_loader, val_loader, pos_weight = build_dataloaders(
            args.data_dir, args.batch_size, args.val_split, args.seed
        )
        print(f"Training images: {len(train_loader.dataset)} | Validation images: {len(val_loader.dataset)}")
        model, _ = train_on_loaders(
            train_loader, val_loader, pos_weight, device,
            args.epochs, args.fine_tune_epochs, resume_from=args.resume,
        )

    out_path = args.data_dir / "models" / "trained_model.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"\nModel saved to {out_path}")


if __name__ == "__main__":
    main()
