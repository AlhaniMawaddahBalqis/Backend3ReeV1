import tensorflow as tf
import numpy as np
from flask import Flask, request, jsonify
from PIL import Image
import io

print("--> Loading model...")
model = tf.keras.models.load_model("mobilenetv2_model4.keras", safe_mode=False)
print("--> Model loaded successfully.")

print("--> Loading labels...")
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]
print(f"--> {len(labels)} labels loaded.")

app = Flask(__name__)


def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


@app.route("/classify", methods=["POST"])
def classify_image():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    image_bytes = file.read()

    try:
        processed = preprocess_image(image_bytes)
        prediction = model.predict(processed)
        index = np.argmax(prediction[0])
        label = labels[index]
        confidence = float(prediction[0][index])

        return jsonify(
            {
                "label": label,
                "confidence": confidence,
                "all_predictions": {
                    labels[i]: float(prediction[0][i]) for i in range(len(labels))
                },
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify(
        {"status": "healthy", "model_loaded": True, "num_labels": len(labels)}
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
