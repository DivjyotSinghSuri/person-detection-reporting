# Person Detection and Reporting

Technical assessment for the AI/ML Computer Vision Intern role at Hypotenuse Analytics.

## Overview

This project uses a pretrained YOLO11n model to detect objects in an image, generate predictions in JSON format, and report person counts at different confidence thresholds. OpenCV is used to annotate qualifying person detections with bounding boxes and confidence scores.

## Tech Stack

- Python 3.12.10
- YOLO11n (pretrained on COCO)
- Ultralytics 8.4.230
- OpenCV 5.1.0.95
- pytest 9.2.0

The project was developed and tested on macOS using CPU inference.

## Project Structure

```
person-detection/
├── images/
│   └── input.jpg
├── outputs/
│   ├── annotated.jpg
│   └── detections.json
├── tests/
│   └── test_person_report.py
├── inference.py
├── person_report.py
├── sample_detections.json
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

The pretrained YOLO11n weights are downloaded automatically during the first inference run. An internet connection is required for the initial download.

## Running Inference

From the project directory, run:

```bash
python inference.py
```

The script runs object detection on `images/input.jpg` using the CPU at a confidence threshold of 0.25.

It generates two output files:

- `outputs/detections.json`: Model predictions in the required frame-wise JSON format.
- `outputs/annotated.jpg`: Input image with bounding boxes and confidence scores for person detections accepted at 0.50.

## Generating the Person Report

```bash
python person_report.py outputs/detections.json --threshold 0.25
```

```bash
python person_report.py outputs/detections.json --threshold 0.50
```

The reporting script accepts an optional confidence threshold, which defaults to 0.50.

It reports the person count for each frame, total person count and the highest-count frame. In case of a tie, the lowest frame number is selected.

The script also handles missing files, invalid JSON, invalid thresholds and empty input.

## Threshold Comparison

| Metric | Threshold 0.25 | Threshold 0.50 |
|---|---:|---:|
| Frame 1 | 5 | 4 |
| Total person count | 5 | 4 |
| Highest-count frame | 1 | 1 |

At a confidence threshold of 0.25, the model detected five people. Increasing the threshold to 0.50 reduced the count to four because one person detection had a confidence score below 0.50.

A lower threshold retains more potential detections, while a higher threshold filters uncertain predictions. However, a higher confidence threshold does not necessarily guarantee better detection accuracy.

## Validation

The reporting script was validated against the provided sample
JSON and generated model predictions.

The following cases were checked:

- Person counting at different confidence thresholds
- Confidence equal to the threshold
- Empty input and frames with zero detections
- Tie-breaking between frames
- Missing files and invalid JSON
- Invalid confidence thresholds

The provided sample JSON produced the expected frame counts
of 1, 2 and 0 at a threshold of 0.50, with a total of 3
and frame 2 as the highest-count frame.

## Limitations

Detection performance may be affected by occlusion, lighting, object size and distance from the camera. The current implementation uses pretrained model weights without additional training or fine-tuning.

## Author

Divjyot Singh Suri