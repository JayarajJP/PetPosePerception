
# ============================================================
# PET POSE PERCEPTION - MODEL EVALUATION
# Model: MobileNetV3-Small
# Classes: Sitting, Standing, Lying
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATA_DIR = "processed_dataset"
MODEL_PATH = "best_model_final.pth"

IMAGE_SIZE = 224
BATCH_SIZE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("================================")
print("PET POSE MODEL EVALUATION")
print("================================")

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# 3. IMAGE TRANSFORMATIONS
# ============================================================

test_transforms = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 4. LOAD TEST DATASET
# ============================================================

test_dataset = datasets.ImageFolder(
    root=f"{DATA_DIR}/test",
    transform=test_transforms
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2
)

class_names = test_dataset.classes

print("\nClasses:", class_names)
print("Total test images:", len(test_dataset))


# ============================================================
# 5. LOAD TRAINED MOBILENETV3-SMALL MODEL
# ============================================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = models.mobilenet_v3_small(weights=None)

# Replace final classification layer
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(checkpoint["class_names"])
)

# Load trained model weights
model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()

print("\nModel loaded successfully.")


# ============================================================
# 6. RUN TEST PREDICTIONS
# ============================================================

all_predictions = []
all_labels = []

all_confidences = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        # Forward pass
        outputs = model(images)

        # Convert outputs into probabilities
        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        # Get predicted class
        confidences, predictions = torch.max(
            probabilities,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

        all_confidences.extend(
            confidences.cpu().numpy()
        )


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

print("\n================================")
print("TEST RESULTS")
print("================================")

print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"Correct Predictions: "
    f"{sum(p == l for p, l in zip(all_predictions, all_labels))}"
)

print(
    f"Incorrect Predictions: "
    f"{sum(p != l for p, l in zip(all_predictions, all_labels))}"
)

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)


# ============================================================
# 8. GENERATE CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(7, 6))

plt.imshow(
    cm,
    interpolation="nearest",
    cmap="Blues"
)

plt.title(
    "Pet Pose Classification - Confusion Matrix"
)

plt.colorbar()

plt.xticks(
    range(len(class_names)),
    class_names
)

plt.yticks(
    range(len(class_names)),
    class_names
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

# Display prediction counts in each cell
for i in range(len(class_names)):

    for j in range(len(class_names)):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black",
            fontsize=12
        )

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. CONFIDENCE ANALYSIS
# ============================================================

average_confidence = sum(all_confidences) / len(all_confidences)

print("\n================================")
print("CONFIDENCE ANALYSIS")
print("================================")

print(
    f"Average prediction confidence: "
    f"{average_confidence * 100:.2f}%"
)

print("\nEvaluation completed successfully.")

print("Confusion matrix saved as: confusion_matrix.png")
