from ultralytics import YOLO
import json
import cv2

INFERENCE_THRESHOLD = 0.25
ANNOTATION_THRESHOLD = 0.50

model = YOLO("yolo11n.pt")

image_path = "images/input.jpg"
image = cv2.imread(image_path)

if image is None:
    raise ValueError(f"Unable to load image: {image_path}")

results = model.predict(
    source=image_path,
    conf=INFERENCE_THRESHOLD,
    device="cpu"
)

result = results[0]
boxes = result.boxes

detections = []

for box in boxes:
    class_id = int(box.cls.item())
    confidence = box.conf.item()
    label = model.names[class_id]

    # Annotate only qualifying person detections
    if label == "person" and confidence >= ANNOTATION_THRESHOLD:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        text = f"{label} {confidence:.2f}"

        cv2.putText(
            image,
            text,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    detection = {
        "label": label,
        "confidence": confidence
    }

    detections.append(detection)

data = [
    {
        "frame": 1,
        "detections": detections
    }
]

if not cv2.imwrite("outputs/annotated.jpg", image):
    raise OSError("Failed to save annotated image")

with open("outputs/detections.json", "w", encoding="utf-8") as file:
    json.dump(data, file, indent=4)

print("Predictions saved to outputs/detections.json")
print("Annotated image saved to outputs/annotated.jpg")