import os
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import tensorflow as tf
import numpy as np
from PIL import Image
import mysql.connector

# -----------------------------
# App setup
# -----------------------------
app = Flask(__name__)
app.secret_key = "your_secret_key"

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "model.keras")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

# -----------------------------
# Load model
# -----------------------------
print("\n🔄 Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")

# -----------------------------
# MySQL connection
# -----------------------------
def get_db():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",
        database="mobilenet_app"
    )

# -----------------------------
# Helpers
# -----------------------------
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]
    )

def prepare_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# -----------------------------
# Prediction
# -----------------------------
def predict_image(image_path):
    img = prepare_image(image_path)
    prediction = model.predict(img)[0][0]

    print("🔍 RAW VALUE:", prediction)

    # 0 = AI, 1 = Real
    if prediction > 0.5:
        return "Real Image", round(float(prediction) * 100, 2)
    else:
        return "AI Generated Image", round((1 - float(prediction)) * 100, 2)

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")

    if file is None or file.filename == "":
        flash("No file selected")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Invalid file type")
        return redirect(url_for("index"))

    filename = secure_filename(file.filename)
    save_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(save_path)

    print("\n📥 FILE RECEIVED:", filename)

    label, confidence = predict_image(save_path)

    print("🧠 LABEL:", label)
    print("📊 CONFIDENCE:", confidence)

    # -----------------------------
    # Save to MySQL
    # -----------------------------
    try:
        db = get_db()
        cursor = db.cursor()
        cursor.execute(
            "INSERT INTO predictions (filename, predicted_class, confidence) VALUES (%s, %s, %s)",
            (filename, label, confidence)
        )
        db.commit()
        cursor.close()
        db.close()
        print("✅ Saved to database")
    except Exception as e:
        print("❌ Database error:", e)

    return render_template(
        "result.html",
        result=label,
        confidence=confidence,
        image=filename
    )

# -----------------------------
# History
# -----------------------------
@app.route("/history")
def history():
    try:
        db = get_db()
        cursor = db.cursor()
        cursor.execute("SELECT * FROM predictions ORDER BY created_at DESC")
        records = cursor.fetchall()
        cursor.close()
        db.close()
    except Exception as e:
        print("❌ Database error:", e)
        records = []

    return render_template("history.html", records=records)

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    print("\n🚀 Server starting...")
    app.run(debug=True)