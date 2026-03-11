import os
import random
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

class ModelTester:
    def __init__(self, model_path, test_images_dir, output_dir):
        self.model = YOLO(model_path)
        self.test_dir = test_images_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def run_random_tests(self, num_images=5):
        # Verify paths exist before running
        if not os.path.exists(self.test_dir):
            print(f"❌ Error: Test Images not found at: {self.test_dir}")
            return
        
        # Get random images
        all_files = [f for f in os.listdir(self.test_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if not all_files:
            print("No images found in test directory!")
            return
        
        selected_files = random.sample(all_files, min(num_images, len(all_files)))
        
        print(f"🧪 Testing on {len(selected_files)} random images...")

        for file_name in selected_files:
            image_path = os.path.join(self.test_dir, file_name)
            
            # Run Prediction
            results = self.model.predict(image_path, conf=0.25)
            result = results[0]
            
            # Create Visualization
            pred_plot = result.plot() # Returns BGR numpy array
            pred_rgb = cv2.cvtColor(pred_plot, cv2.COLOR_BGR2RGB)
            
            # Save to Results
            plt.figure(figsize=(10, 8))
            plt.imshow(pred_rgb)
            plt.axis('off')
            plt.title(f"Prediction: {file_name}")
            
            save_path = os.path.join(self.output_dir, f"test_result_{file_name}")
            plt.savefig(save_path)
            plt.close()
            
            print(f"Saved result to: {save_path}")

if __name__ == "__main__":
    # Get the folder where THIS script (testing.py) is located
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Get the Project Root
    project_root = os.path.dirname(current_dir)
    
    # Define paths relative to the Project Root
    model_path = os.path.join(project_root, 'models', 'best.pt')
    test_images_dir = os.path.join(project_root, 'dataset', 'test', 'images')
    results_dir = os.path.join(project_root, 'results')

    print(f"Project Root detected: {project_root}")
    
    tester = ModelTester(model_path, test_images_dir, results_dir)
    tester.run_random_tests(5)