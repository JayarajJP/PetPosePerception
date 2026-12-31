
# ============================================================
# PET POSE PERCEPTION
# Improved MobileNetV3-Small Training
# Two-stage Transfer Learning
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import copy
import random

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_DIR = "processed_dataset"

MODEL_PATH = "best_model.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 8

# Stage 1: Train classification head
FROZEN_EPOCHS = 4
FROZEN_LR = 0.0005

# Stage 2: Fine-tune complete model
FINETUNE_EPOCHS = 25
FINETUNE_LR = 0.00002

EARLY_STOPPING_PATIENCE = 7

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Reproducibility
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("================================")
print("PET POSE MODEL TRAINING")
print("================================")

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 3. IMAGE TRANSFORMATIONS
# ============================================================

train_transforms = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(degrees=8),

    transforms.ColorJitter(
        brightness=0.12,
        contrast=0.12,
        saturation=0.10
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


val_transforms = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 4. LOAD DATASETS
# ============================================================

train_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "train"),
    transform=train_transforms
)

val_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "val"),
    transform=val_transforms
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=(DEVICE.type == "cuda")
)

class_names = train_dataset.classes

NUM_CLASSES = len(class_names)

print("\nClasses:", class_names)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# 5. LOAD PRETRAINED MOBILENETV3-SMALL
# ============================================================

print("\nLoading pretrained MobileNetV3-Small...")

weights = models.MobileNet_V3_Small_Weights.DEFAULT

model = models.mobilenet_v3_small(
    weights=weights
)

# Replace final classification layer
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    NUM_CLASSES
)

model = model.to(DEVICE)


# ============================================================
# 6. LOSS FUNCTION
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# 7. TRAINING FUNCTION
# ============================================================

def train_one_epoch(model, loader, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ============================================================
# 8. VALIDATION FUNCTION
# ============================================================

def validate(model, loader):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ============================================================
# 9. FREEZE FEATURE EXTRACTOR
# ============================================================

print("\nStage 1: Training classification layer")

for parameter in model.features.parameters():
    parameter.requires_grad = False

optimizer = optim.AdamW(
    model.classifier.parameters(),
    lr=FROZEN_LR,
    weight_decay=0.01
)


# ============================================================
# 10. TRACK TRAINING RESULTS
# ============================================================

best_val_loss = float("inf")
best_val_accuracy = 0.0

best_weights = copy.deepcopy(model.state_dict())

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

epochs_without_improvement = 0

total_epochs = FROZEN_EPOCHS + FINETUNE_EPOCHS


# ============================================================
# 11. STAGE 1 TRAINING
# ============================================================

for epoch in range(FROZEN_EPOCHS):

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer
    )

    val_loss, val_acc = validate(
        model,
        val_loader
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(
        f"\nEpoch {epoch + 1}/{total_epochs} "
        f"[Frozen Features]"
    )

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_val_accuracy = val_acc

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


# ============================================================
# 12. UNFREEZE FEATURE EXTRACTOR
# ============================================================

print("\nStage 2: Fine-tuning complete model")

for parameter in model.features.parameters():
    parameter.requires_grad = True

optimizer = optim.AdamW(
    model.parameters(),
    lr=FINETUNE_LR,
    weight_decay=0.01
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)


# ============================================================
# 13. STAGE 2 TRAINING
# ============================================================

for epoch in range(FINETUNE_EPOCHS):

    current_epoch = FROZEN_EPOCHS + epoch + 1

    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        optimizer
    )

    val_loss, val_acc = validate(
        model,
        val_loader
    )

    scheduler.step(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    print(
        f"\nEpoch {current_epoch}/{total_epochs} "
        f"[Fine-tuning]"
    )

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

    # Save best checkpoint based on validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_val_accuracy = val_acc

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

        print("Best model updated.")

    else:

        epochs_without_improvement += 1

    # Early stopping
    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ============================================================
# 14. RESTORE AND SAVE BEST MODEL
# ============================================================

model.load_state_dict(best_weights)

torch.save({

    "model_state_dict": best_weights,

    "class_names": class_names,

    "image_size": IMAGE_SIZE,

    "architecture": "MobileNetV3-Small",

    "normalization_mean": [0.485, 0.456, 0.406],

    "normalization_std": [0.229, 0.224, 0.225]

}, MODEL_PATH)


# ============================================================
# 15. FINAL TRAINING SUMMARY
# ============================================================

print("\n================================")
print("TRAINING COMPLETED")
print("================================")

print(
    f"Best validation accuracy: "
    f"{best_val_accuracy:.2f}%"
)

print(
    f"Best validation loss: "
    f"{best_val_loss:.4f}"
)

print("Saved model:", MODEL_PATH)


# ============================================================
# 16. PLOT TRAINING RESULTS
# ============================================================

epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.plot(
    epochs,
    train_losses,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training and Validation Loss")

plt.legend()


plt.subplot(1, 2, 2)

plt.plot(
    epochs,
    train_accuracies,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracies,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.title("Training and Validation Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    "training_results_v2.png",
    dpi=300
)

plt.show()

print("\nTraining graph saved: training_results_v2.png")
