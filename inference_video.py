
# ============================================================
# PET POSE PERCEPTION - VIDEO INFERENCE
# Dog Detection: YOLOv8n
# Pose Classification: MobileNetV3-Small
# Features: Confidence Filtering, Temporal Smoothing,
#           Unknown Detection and Visualization
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import csv
from collections import deque, Counter

import cv2
import torch
import torch.nn as nn

from PIL import Image
from torchvision import transforms, models
from ultralytics import YOLO


# ============================================================
# 2. CONFIGURATION
# ============================================================

DETECTOR_WEIGHTS = "yolov8n.pt"

IMAGE_SIZE = 224

CONFIDENCE_THRESHOLD = 0.45

SMOOTHING_WINDOW = 5
MIN_STABLE_PREDICTIONS = 2

PADDING_RATIO = 0.0

DOG_CLASS_ID = 16

DEVICE = torch.device("cpu")

torch.set_num_threads(2)


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ============================================================
# 4. LOAD MOBILENET CLASSIFIER
# ============================================================

def load_classifier(weights_path):

    print("Loading MobileNetV3-Small...")

    checkpoint = torch.load(
        weights_path,
        map_location=DEVICE,
        weights_only=False
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v3_small(
        weights=None
    )

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("Classifier loaded.")
    print("Classes:", class_names)

    return model, class_names


# ============================================================
# 5. LOAD YOLO DOG DETECTOR
# ============================================================

def load_detector():

    print("Loading YOLOv8n dog detector...")

    detector = YOLO(DETECTOR_WEIGHTS)

    print("Dog detector loaded.")

    return detector


# ============================================================
# 6. DETECT DOG
# ============================================================

def detect_dog(frame, detector):

    results = detector.predict(
        source=frame,
        imgsz=416,
        conf=0.25,
        classes=[DOG_CLASS_ID],
        device="cpu",
        verbose=False
    )

    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:

        return None, None

    # Select largest detected dog
    best_box = max(
        boxes,
        key=lambda box: (
            (box.xyxy[0][2] - box.xyxy[0][0]) *
            (box.xyxy[0][3] - box.xyxy[0][1])
        )
    )

    x1, y1, x2, y2 = best_box.xyxy[0].tolist()

    height, width = frame.shape[:2]

    box_width = x2 - x1
    box_height = y2 - y1

    pad_x = int(box_width * PADDING_RATIO)
    pad_y = int(box_height * PADDING_RATIO)

    x1 = max(0, int(x1) - pad_x)
    y1 = max(0, int(y1) - pad_y)

    x2 = min(width, int(x2) + pad_x)
    y2 = min(height, int(y2) + pad_y)

    if x2 <= x1 or y2 <= y1:

        return None, None

    dog_crop = frame[y1:y2, x1:x2]

    if dog_crop.size == 0:

        return None, None

    return dog_crop, (x1, y1, x2, y2)


# ============================================================
# 7. CLASSIFY DOG POSE
# ============================================================

def classify_pose(frame, model, class_names):

    rgb_image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb_image)

    image_tensor = transform(
        pil_image
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = torch.max(
            probabilities,
            dim=1
        )

    confidence = confidence.item()

    predicted_class = class_names[
        prediction.item()
    ]

    probability_details = {
        class_names[i]: round(
            probabilities[0][i].item() * 100,
            2
        )
        for i in range(len(class_names))
    }

    print("Pose probabilities:", probability_details)

    if confidence < CONFIDENCE_THRESHOLD:

        return "unknown", confidence

    return predicted_class, confidence


# ============================================================
# 8. TEMPORAL SMOOTHING
# ============================================================

def smooth_prediction(raw_prediction, history):

    history.append(raw_prediction)

    # Count recent known predictions
    known_predictions = [
        prediction
        for prediction in history
        if prediction != "unknown"
    ]

    if not known_predictions:

        return "unknown"

    counts = Counter(known_predictions)

    stable_class, stable_count = counts.most_common(1)[0]

    if stable_count >= MIN_STABLE_PREDICTIONS:

        return stable_class

    return "unknown"


# ============================================================
# 9. VISUALIZATION
# ============================================================

def visualize_prediction(
    frame,
    bounding_box,
    predicted_class,
    confidence
):

    display_frame = frame.copy()

    colors = {
        "sitting": (0, 255, 0),
        "standing": (255, 150, 0),
        "lying": (255, 0, 255),
        "unknown": (0, 165, 255)
    }

    color = colors.get(
        predicted_class,
        (255, 255, 255)
    )

    if bounding_box is not None:

        x1, y1, x2, y2 = bounding_box

        cv2.rectangle(
            display_frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"{predicted_class.upper()} "
            f"| {confidence * 100:.1f}%"
        )

        cv2.putText(
            display_frame,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.rectangle(
        display_frame,
        (10, 10),
        (350, 85),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        display_frame,
        f"POSE: {predicted_class.upper()}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.putText(
        display_frame,
        f"Confidence: {confidence * 100:.1f}%",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    cv2.imshow(
        "Pet Pose Perception",
        display_frame
    )


# ============================================================
# 10. PROCESS VIDEO
# ============================================================

def process_video(
    video_path,
    weights_path,
    output_path,
    show=False
):

    classifier, class_names = load_classifier(
        weights_path
    )

    detector = load_detector()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    print("\nVideo processing started.")
    print("Total frames:", total_frames)
    print("FPS:", fps)

    frame_number = 0

    history = deque(
        maxlen=SMOOTHING_WINDOW
    )

    try:

        with open(
            output_path,
            "w",
            newline=""
        ) as csv_file:

            writer = csv.writer(csv_file)

            writer.writerow([
                "frame_number",
                "predicted_class",
                "confidence_score"
            ])

            while True:

                ret, frame = cap.read()

                if not ret:

                    break

                # Detect dog
                dog_crop, bounding_box = detect_dog(
                    frame,
                    detector
                )

                if dog_crop is None:

                    raw_prediction = "unknown"
                    confidence = 0.0

                else:

                    # Classify pose
                    raw_prediction, confidence = classify_pose(
                        dog_crop,
                        classifier,
                        class_names
                    )

                # Apply temporal smoothing
                final_prediction = smooth_prediction(
                    raw_prediction,
                    history
                )

                # Save CSV result
                writer.writerow([
                    frame_number,
                    final_prediction,
                    round(confidence, 4)
                ])

                # Optional visualization
                if show:

                    visualize_prediction(
                        frame,
                        bounding_box,
                        final_prediction,
                        confidence
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):

                        print("Visualization stopped.")

                        break

                frame_number += 1

                if frame_number % 100 == 0:

                    print(
                        f"Processed {frame_number}/{total_frames} frames"
                    )

    finally:

        cap.release()

        if show:

            cv2.destroyAllWindows()

    print("\n================================")
    print("VIDEO INFERENCE COMPLETED")
    print("================================")

    print("Processed frames:", frame_number)
    print("Output CSV:", output_path)


# ============================================================
# 11. COMMAND LINE ARGUMENTS
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Pet Pose Perception Video Inference"
    )

    parser.add_argument(
        "--video",
        required=True
    )

    parser.add_argument(
        "--weights",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    parser.add_argument(
        "--show",
        action="store_true"
    )

    args = parser.parse_args()

    process_video(
        video_path=args.video,
        weights_path=args.weights,
        output_path=args.output,
        show=args.show
    )


# ============================================================
# 12. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
