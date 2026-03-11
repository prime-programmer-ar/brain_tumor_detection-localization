from ultralytics import YOLO
from PIL import Image
import numpy as np

class TumorDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)

    def predict(self, image_path):
        # Run prediction
        results = self.model.predict(image_path, conf=0.25)
        result = results[0]
        
        # Get annotated image
        img_array = result.plot()
        
        # Get text summary
        class_map = result.names
        detections = []
        status_color = "#198754" # Green (Healthy)

        if len(result.boxes) > 0:
            status_color = "#dc3545" # Red (Tumor)
            for box in result.boxes:
                cls_id = int(box.cls[0])
                label = class_map[cls_id]
                conf = float(box.conf[0])
                detections.append(f"{label} ({conf:.1%})")
            summary = "Detected: " + ", ".join(detections)
        else:
            summary = "No Tumor Detected (Healthy)"

        return img_array, summary, status_color