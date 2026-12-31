# Pet Pose Perception

**Computer Vision Assignment – 2026**

A computer vision system that detects dogs in video frames and classifies their body posture into three categories: lying, sitting and standing.

## Models Used

- **YOLOv8n:** Dog detection.
- **MobileNetV3-Small:** Body posture classification.
- **PyTorch:** Model training and inference.
- **OpenCV:** Video processing.

## Dataset

The dataset contains three classes: lying, sitting and standing.

| Split | Images |
|---|---:|
| Training | 120 |
| Validation | 30 |
| Testing | 30 |
| **Total** | **180** |

## Performance

**Test Accuracy: 76.67% (23/30 images)**

Refer to the `results/` directory for the confusion matrix and sample video predictions.

## Project Structure

```text
PetPosePerception/
├── dataset/
├── processed_dataset/
├── docs/Pet_Pose_Perception_Design_Document.pdf
├── results/
├── train.py
├── test.py
├── prepare_dataset.py
├── inference_video.py
├── requirements.txt
├── best_model_final.pth
└── yolov8n.pt
```

## Installation

Python 3.10 is recommended.

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Model Weights

Download both required model files from Google Drive:

[**Download Model Weights**](https://drive.google.com/drive/folders/1RmM2Km7V6FY9GzGsitxgfFo-NPFtn7rF?usp=sharing)

Place both files in the project root directory.

## Run Video Inference

```bash
python inference_video.py \
    --video path/to/video.mp4 \
    --weights best_model_final.pth \
    --output predictions.csv
```

Output CSV columns:

`frame_number,predicted_class,confidence_score`

## Documentation

The design document is available in the `docs/` directory.

## Author

**Jayaraj J P**  
B.E. Mechatronics Engineering
