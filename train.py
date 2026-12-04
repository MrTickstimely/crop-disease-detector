import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import timm
from torchvision import datasets
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image

# ---------- Config ----------
DATA_DIR = "."
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VALID_DIR = os.path.join(DATA_DIR, "valid")
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = "best_model.pth"

# ---------- Augmentation (simulates real-world degradation) ----------
train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.ImageCompression(quality_lower=40, quality_upper=90, p=0.3),
    A.Rotate(limit=20, p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

valid_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

# ---------- Dataset wrapper (ImageFolder + albumentations) ----------
class AlbumentationsImageFolder(datasets.ImageFolder):
    def __init__(self, root, transform=None):
        super().__init__(root)
        self.alb_transform = transform

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = np.array(Image.open(path).convert("RGB"))
        if self.alb_transform:
            image = self.alb_transform(image=image)["image"]
        return image, target


def evaluate(model, loader, criterion):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss_sum += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
    return loss_sum / total, correct / total


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    correct, total, loss_sum = 0, 0, 0.0
    for i, (images, labels) in enumerate(loader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        if i % 50 == 0:
            print(f"  batch {i}/{len(loader)} - loss: {loss.item():.4f}")

    return loss_sum / total, correct / total


def main():
    print(f"Using device: {DEVICE}")

    train_dataset = AlbumentationsImageFolder(TRAIN_DIR, transform=train_transform)
    valid_dataset = AlbumentationsImageFolder(VALID_DIR, transform=valid_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=True)
    valid_loader = DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=NUM_WORKERS, pin_memory=True)

    num_classes = len(train_dataset.classes)
    print(f"Found {num_classes} classes, {len(train_dataset)} train images, {len(valid_dataset)} valid images")

    # ---------- Model ----------
    model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=num_classes)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    # ---------- Stage 1: train only the classifier head ----------
    print("\n=== Stage 1: training classifier head (backbone frozen) ===")
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(model.get_classifier().parameters(), lr=1e-3)

    best_val_acc = 0.0
    EPOCHS_STAGE1 = 3

    for epoch in range(EPOCHS_STAGE1):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, valid_loader, criterion)
        print(f"[Stage1 Epoch {epoch+1}/{EPOCHS_STAGE1}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"time={time.time()-start:.1f}s")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    # ---------- Stage 2: unfreeze everything, fine-tune at low LR ----------
    print("\n=== Stage 2: fine-tuning full model ===")
    for param in model.parameters():
        param.requires_grad = True

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    EPOCHS_STAGE2 = 5

    for epoch in range(EPOCHS_STAGE2):
        start = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, valid_loader, criterion)
        print(f"[Stage2 Epoch {epoch+1}/{EPOCHS_STAGE2}] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
              f"time={time.time()-start:.1f}s")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

    print(f"\nBest validation accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()