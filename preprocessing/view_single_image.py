import cv2
import os
import matplotlib.pyplot as plt


filename = 'Meningioma_train_0731'  
split = 'train'                    
dataset_root = '.' # Current directory as root was used as that time this was was in the same directory,
# where the original dataset files were present.                 

# Define paths
img_path = os.path.join(dataset_root, split, 'images', filename + '.jpg')
lbl_path = os.path.join(dataset_root, split, 'labels', filename + '.txt')

# Define Class Names for display
class_names = {0: 'Glioma', 1: 'Meningioma', 2: 'No Tumor', 3: 'Pituitary'}

def show_specific_image():
    # Check if files exist
    if not os.path.exists(img_path):
        print(f"Error: Image not found at {img_path}")
        return
    if not os.path.exists(lbl_path):
        print(f"Warning: Label file not found at {lbl_path} (No box will be drawn)")
        lines = []
    else:
        with open(lbl_path, 'r') as f:
            lines = f.readlines()

    # Load Image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    print(f"Image: {filename} | Label lines found: {len(lines)}")

    # Draw Boxes
    for line in lines:
        parts = line.strip().split()
        class_id = int(parts[0])
        x_c, y_c, box_w, box_h = map(float, parts[1:])

        # Convert YOLO (normalized) to Pixels
        x1 = int((x_c - box_w / 2) * w)
        y1 = int((y_c - box_h / 2) * h)
        x2 = int((x_c + box_w / 2) * w)
        y2 = int((y_c + box_h / 2) * h)

        # Draw Rectangle & Text
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = class_names.get(class_id, str(class_id))
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show
    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis('off')
    plt.title(f"{filename} (Split: {split})")
    plt.show()

if __name__ == "__main__":
    show_specific_image()