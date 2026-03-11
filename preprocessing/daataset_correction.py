import os
import shutil


source_train = "Train"  
source_val = "Val"      

# (the script was inintially run inside the YOLO_Dataset_Final directory, which was
# a separate directory in which we did preprocessing only and then moved to 
# COLAB for training purposes)
output_dir = "YOLO_Dataset_Final"


class_map = {
    "Glioma": 0,
    "Meningioma": 1,
    "No Tumor": 2,
    "Pituitary": 3
}

def process_dataset(source_root, split_name):
    print(f"--- Processing {split_name} set ---")
    
    # Create destination paths 
    dest_images = os.path.join(output_dir, split_name, "images")
    dest_labels = os.path.join(output_dir, split_name, "labels")
    os.makedirs(dest_images, exist_ok=True)
    os.makedirs(dest_labels, exist_ok=True)

    # Loop through each Class Folder
    for class_name, class_id in class_map.items():
        class_folder = os.path.join(source_root, class_name)
        
        # Check if folder exists 
        if not os.path.exists(class_folder):
            print(f"Warning: Folder {class_folder} not found. Skipping.")
            continue
            
        # Locate the inner 'images' and 'labels' folders
        src_img_dir = os.path.join(class_folder, "images")
        src_lbl_dir = os.path.join(class_folder, "labels")
        
        if not os.path.exists(src_img_dir) or not os.path.exists(src_lbl_dir):
            print(f"Skipping {class_name}: Missing 'images' or 'labels' subfolder.")
            continue

        # Get list of images
        images = [f for f in os.listdir(src_img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        print(f"Processing {class_name}: {len(images)} images found.")

        for i, filename in enumerate(images):
            # 1. Generate a new, understandable name
            # e.g., "Glioma_train_001.jpg"
            new_name = f"{class_name}_{split_name}_{i+1:04d}"
            
            # 2. Copy Image
            old_img_path = os.path.join(src_img_dir, filename)
            new_img_path = os.path.join(dest_images, new_name + ".jpg")
            shutil.copy(old_img_path, new_img_path)
            
            # 3. Process & Copy Label
            # Find the matching text file (same name as image)
            label_name = os.path.splitext(filename)[0] + ".txt"
            old_lbl_path = os.path.join(src_lbl_dir, label_name)
            new_lbl_path = os.path.join(dest_labels, new_name + ".txt")
            
            if os.path.exists(old_lbl_path):
                # Read the old label
                with open(old_lbl_path, 'r') as f:
                    lines = f.readlines()
                
                # Rewrite label with CORRECT Class ID
                # This fixes errors where every file might originally be "0"
                with open(new_lbl_path, 'w') as f_out:
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            # Replace first number with our correct class_id
                            parts[0] = str(class_id)
                            f_out.write(" ".join(parts) + "\n")
            else:
                # If no label exists (and it's not No Tumor), create empty one or warn
                pass 

# Run the function for both sets
process_dataset(source_train, "train")
process_dataset(source_val, "valid") # Renaming 'Val' to standard 'valid'

print("\nSuccess! Use 'YOLO_Dataset_Final' for your training.")