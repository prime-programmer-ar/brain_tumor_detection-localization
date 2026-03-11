import os
import shutil
import random

source_folder = 'train' 
dest_folder = 'Test'
split_ratio = 0.15 

# Setup paths (the scri[t was inintially run inside the YOLO_Dataset_Final directory, which was
# a separate directory in which we did preprocessing only and then moved to 
# COLAB for training purposes)
base_dir = os.getcwd() 

# Source Paths 
images_source = os.path.join(base_dir, source_folder, 'images')
labels_source = os.path.join(base_dir, source_folder, 'labels')

# Destination Paths 
images_dest = os.path.join(base_dir, dest_folder, 'images')
labels_dest = os.path.join(base_dir, dest_folder, 'labels')

def create_test_set():
    # Check if source exists
    if not os.path.exists(images_source):
        print(f"Error: Could not find source folder: {images_source}")
        print("Make sure you are running this script INSIDE 'YOLO_Dataset_Final'!")
        return

    # Create destination folders
    os.makedirs(images_dest, exist_ok=True)
    os.makedirs(labels_dest, exist_ok=True)

    # Get list of all images in Train
    all_images = [f for f in os.listdir(images_source) if f.endswith(('.jpg', '.png', '.jpeg'))]
    total_images = len(all_images)
    
    if total_images == 0:
        print("No images found in Train folder.")
        return

    # Calculate how many to move
    num_to_move = int(total_images * split_ratio)
    print(f"Found {total_images} images in '{source_folder}'.")
    print(f"Moving {num_to_move} random images ({split_ratio*100}%) to '{dest_folder}'...")

    # Shuffle and Select
    random.shuffle(all_images)
    files_to_move = all_images[:num_to_move]

    # Move Files
    count = 0
    for img_file in files_to_move:
        # Move Image
        src_img_path = os.path.join(images_source, img_file)
        dst_img_path = os.path.join(images_dest, img_file)
        
        shutil.move(src_img_path, dst_img_path)
        
        # Move matching label
        # label has same name but .txt extension
        label_file = os.path.splitext(img_file)[0] + '.txt'
        src_label_path = os.path.join(labels_source, label_file)
        dst_label_path = os.path.join(labels_dest, label_file)
        
        if os.path.exists(src_label_path):
            shutil.move(src_label_path, dst_label_path)
        
        count += 1

    print(f"Success! Moved {count} images and their labels to '{dest_folder}'.")
    print(f"New Structure:")
    print(f"  {source_folder}: {len(os.listdir(images_source))} images")
    print(f"  {dest_folder} : {len(os.listdir(images_dest))} images")

if __name__ == "__main__":
    create_test_set()