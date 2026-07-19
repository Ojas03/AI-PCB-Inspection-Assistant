from ultralytics import YOLO
import os


# --------------------------------------------------
# Load Custom PCB Detection Model
# --------------------------------------------------

MODEL_PATH = "models/pcb_detector.pt"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = YOLO(MODEL_PATH)


# --------------------------------------------------
# Detect PCB Defects
# --------------------------------------------------

def detect_defects(image_path, confidence=0.25):

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    results = model.predict(
        source=image_path,
        conf=confidence,
        save=True
    )

    detections = []

    for result in results:

        boxes = result.boxes

        if boxes is None:
            continue

        for box in boxes:

            cls = int(box.cls[0])

            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append({

                "defect": model.names[cls],

                "confidence": round(conf, 3),

                "bbox": [x1, y1, x2, y2]

            })

    return detections


# --------------------------------------------------
# Standalone Testing
# --------------------------------------------------

if __name__ == "__main__":

    IMAGE = "images/PCB-failure.jpg"

    output = detect_defects(IMAGE)

    print("\nDetected Defects\n")

    for defect in output:
        print(defect)