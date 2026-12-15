import io
import pickle
import numpy as np
from PIL import Image
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException

IMG_SIZE = (224, 224)

app = FastAPI(title="Rice Leaf Disease Classifier")

model = tf.keras.models.load_model("mobilenet_rice_model.keras")
with open("classes.pkl", "rb") as f:
    class_names = pickle.load(f)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@app.get("/")
def health_check():
    return {"status": "running", "classes": class_names}


@app.post("/predict")
async def predict_leaf(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    batch = preprocess_image(image_bytes)
    probs = model.predict(batch, verbose=0)[0]

    best_idx = int(np.argmax(probs))
    return {
        "predicted_class": class_names[best_idx],
        "confidence": round(float(probs[best_idx]) * 100, 2),
        "all_probabilities": {
            class_names[i]: round(float(probs[i]) * 100, 2)
            for i in range(len(class_names))
        },
    }