import cv2
import os
import matplotlib.pyplot as plt
import random

# at the time this script was run, it was in the same directory,
# where the original dataset files were present.
dataset_root = "YOLO_Dataset_Final" 
split = "train"  

images_dir = os.path.join(dataset_root, split, "images")
labels_dir = os.path.join(dataset_root, split, "labels")


class_map = {
    0: "Glioma",
    1: "Meningioma",
    2: "No Tumor",
    3: "Pituitary"
}

# Define specific colors for each class (R, G, B)
colors = {
    0: (255, 50, 50),   # Red
    1: (50, 255, 50),   # Green
    2: (50, 50, 255),   # Blue
    3: (255, 255, 50)   # Cyan
}

def view_random_samples(num_samples=3):
    # Check if paths exist
    if not os.path.exists(images_dir):
        print(f"Error: Path not found {images_dir}")
        return

    # Get all image files
    all_images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if not all_images:
        print("No images found in the folder!")
        return

    # Pick random images
    samples = random.sample(all_images, min(num_samples, len(all_images)))

    plt.figure(figsize=(15, 5 * num_samples))

    for i, image_file in enumerate(samples):
        # 1. Load Image
        image_path = os.path.join(images_dir, image_file)
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convert to RGB for display
        h, w, _ = img.shape

        # 2. Load Label
        label_file = os.path.splitext(image_file)[0] + ".txt"
        label_path = os.path.join(labels_dir, label_file)

        box_count = 0
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    box_count += 1
                    class_id = int(parts[0])
                    x_center, y_center = float(parts[1]), float(parts[2])
                    box_w, box_h = float(parts[3]), float(parts[4])

                    # Convert YOLO format (0-1) to Pixel Coordinates
                    x1 = int((x_center - box_w / 2) * w)
                    y1 = int((y_center - box_h / 2) * h)
                    x2 = int((x_center + box_w / 2) * w)
                    y2 = int((y_center + box_h / 2) * h)

                    # Draw Box
                    color = colors.get(class_id, (255, 255, 255))
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

                    # Draw Label Text (with background rectangle for readability)
                    label_text = class_map.get(class_id, f"Class {class_id}")
                    (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    cv2.rectangle(img, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1) # Filled box
                    cv2.putText(img, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

        # 3. Plotting
        plt.subplot(num_samples, 1, i + 1)
        plt.imshow(img)
        plt.axis('off')
        
        status = f"Found {box_count} boxes" if box_count > 0 else "No Boxes (Healthy/Empty)"
        plt.title(f"File: {image_file} | {status}", fontsize=14)

    plt.tight_layout()
    plt.show()

# Run the viewer
view_random_samples(3)