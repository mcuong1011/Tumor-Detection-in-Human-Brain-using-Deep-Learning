# main.py
from flask import Flask, render_template, request, send_from_directory, url_for, flash, redirect
from werkzeug.utils import secure_filename
import numpy as np
import os
import traceback

# Try to import TensorFlow Keras (adjust if you use standalone Keras or PyTorch)
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
except Exception:
    # If you don't have TF installed or you use a different framework,
    # keep model None and the app will start but prediction will error with a clear message.
    load_model = None
    load_img = None
    img_to_array = None

# Config
UPLOAD_SUBFOLDER = "uploads"
MODEL_PATH = os.path.join("models", "model.h5")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}

# Initialize Flask app
app = Flask(__name__)

# Prepare upload folder (absolute path inside project)
app.config["UPLOAD_FOLDER"] = os.path.join(app.root_path, UPLOAD_SUBFOLDER)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Try to load the trained model (fail gracefully if missing)
model = None
model_input_size = (224, 224)  # fallback size

if load_model is not None:
    try:
        model = load_model(MODEL_PATH)
        try:
            shape = getattr(model, "input_shape", None)
            if shape and len(shape) >= 3:
                h, w = shape[1], shape[2]
                if isinstance(h, int) and isinstance(w, int):
                    model_input_size = (h, w)
        except Exception:
            pass
        print(f"[INFO] Model loaded from {MODEL_PATH}. Using input size {model_input_size}")
    except Exception as e:
        print(f"[WARNING] Could not load model from {MODEL_PATH}: {e}")
        traceback.print_exc()
else:
    print("[WARNING] TensorFlow keras imports failed — model functionality disabled.")

# Labels (make sure order matches the model's training label order)
class_labels = ['pituitary', 'glioma', 'notumor', 'meningioma']


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def predict_tumor(image_path):
    """
    Loads image, preprocesses it, runs model prediction and returns (label, confidence_as_fraction).
    confidence is a fraction between 0 and 1.
    """
    if model is None:
        raise RuntimeError("Model not loaded. Make sure models/model.h5 exists and is compatible.")

    # load and preprocess image
    img = load_img(image_path, target_size=model_input_size)
    arr = img_to_array(img).astype("float32")
    arr /= 255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)
    if preds.ndim == 2 and preds.shape[1] >= 1:
        idx = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))
    else:
        idx = int(np.argmax(preds))
        confidence = 1.0

    label = class_labels[idx] if idx < len(class_labels) else f"class_{idx}"
    return label, confidence  # confidence is fraction (0..1)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part in the request")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No selected file")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(save_path)

            try:
                label, confidence = predict_tumor(save_path)
                # Pass numeric percent (not string with %)
                percent = round(confidence * 100, 2)
                file_url = url_for("get_uploaded_file", filename=filename)
                return render_template(
                    "index.html",
                    result=label,
                    confidence=percent,  # number like 85.32
                    file_path=file_url,
                )
            except Exception as e:
                traceback.print_exc()
                flash(f"Prediction failed: {e}")
                return render_template("index.html", result=None)

        else:
            flash("File extension not allowed. Allowed: " + ", ".join(sorted(ALLOWED_EXTENSIONS)))
            return redirect(request.url)

    return render_template("index.html", result=None)


@app.route(f"/{UPLOAD_SUBFOLDER}/<filename>")
def get_uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    # Use the venv python to run this script:
    # .\venv\Scripts\python.exe main.py
    app.run(host="0.0.0.0", port=5000, debug=True)
