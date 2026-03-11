import os
import glob
from collections import Counter


folders = ['train', 'valid', 'Test'] 

# Map IDs to names for readability
class_names = {
    0: 'Glioma',
    1: 'Meningioma',
    2: 'No Tumor',
    3: 'Pituitary'
}

def analyze_dataset():
    print(f"{'SPLIT':<10} | {'IMAGES':<8} | {'LABELS':<8} | {'GLIOMA':<8} {'MENIN':<8} {'NOTUM':<8} {'PITUIT':<8}")
    print("-" * 85)

    file_sets = {} # To store filenames for duplicate checking
    
    for split in folders:
        # Setup paths
        img_path = os.path.join(split, 'images')
        lbl_path = os.path.join(split, 'labels')
        
        if not os.path.exists(img_path):
            print(f"Warning: Folder '{split}' not found. Check casing (train vs Train)!")
            continue

        # Get Files
        images = [os.path.basename(x) for x in glob.glob(os.path.join(img_path, '*.*'))]
        labels = glob.glob(os.path.join(lbl_path, '*.txt'))
        
        # Store for duplicate check
        file_sets[split] = set(images)

        # Count Classes in Labels
        class_counts = Counter()
        for label_file in labels:
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        class_id = int(parts[0])
                        class_counts[class_id] += 1

        # Print Row
        c = class_counts
        print(f"{split:<10} | {len(images):<8} | {len(labels):<8} | {c[0]:<8} {c[1]:<8} {c[2]:<8} {c[3]:<8}")

    print("-" * 85)
    
    # 5. Check for Duplicates (Data Leakage)
    print("\n--- DUPLICATE CHECK ---")
    folder_list = list(file_sets.keys())
    overlaps_found = False
    
    for i in range(len(folder_list)):
        for j in range(i + 1, len(folder_list)):
            f1, f2 = folder_list[i], folder_list[j]
            overlap = file_sets[f1].intersection(file_sets[f2])
            if len(overlap) > 0:
                print(f"❌ CRITICAL ERROR: Found {len(overlap)} duplicate images between '{f1}' and '{f2}'!")
                overlaps_found = True
            else:
                print(f"✅ No overlap between '{f1}' and '{f2}'.")

    if not overlaps_found:
        print("\n✅ PASSED: No data leakage detected.")

if __name__ == "__main__":
    analyze_dataset()