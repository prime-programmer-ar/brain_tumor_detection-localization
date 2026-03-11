import os
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image
from src.inference import TumorDetector





# This is a flask app that will host the AI model for tumor detection
# Acess it using http://127.0.0.1:5000 on your browser after running this script
app = Flask(__name__)

# Get directory of main.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths relative to main.py
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best.pt')
TEMPLATE_FOLDER = os.path.join(BASE_DIR, 'templates')
STATIC_FOLDER = os.path.join(BASE_DIR, 'static')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.template_folder = TEMPLATE_FOLDER
app.static_folder = STATIC_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize AI
print("Loading AI Model...")
if os.path.exists(MODEL_PATH):
    detector = TumorDetector(MODEL_PATH)
    print("Model Loaded Successfully!")
else:
    print(f"CRITICAL: Model not found at {MODEL_PATH}")
    print("Please make sure 'best.pt' is inside the 'models' folder.")
    detector = None

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files: return "No file"
        file = request.files['file']
        if file.filename == '': return "No file"

        if file and detector:
            # 1. Save Upload
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # 2. Predict
            img_array, summary, color = detector.predict(filepath)
            
            # 3. Save Result
            output_filename = 'pred_' + filename
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            Image.fromarray(img_array[..., ::-1]).save(output_path)

            return render_template('index.html', 
                                   uploaded_image=output_filename, 
                                   prediction_text=summary,
                                   status_color=color)

    return render_template('index.html')

if __name__ == '__main__':
    print(f"Starting Web App on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)