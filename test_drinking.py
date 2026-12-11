
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_PATH = "models/har_combined_best.keras"
CLASS_PATH = "models/har_combined_class_names.json"

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

image_path = input("Enter drinking image path: ").strip('"')
image = Image.open(image_path).convert("RGB")
image = image.resize((160, 160))

image_array = np.array(image, dtype=np.float32)
image_array = np.expand_dims(image_array, axis=0)
image_array = preprocess_input(image_array)

predictions = model.predict(image_array, verbose=0)[0]

for i in np.argsort(predictions)[::-1][:15]:
    print(f"{class_names[i]}: {predictions[i] * 100:.2f}%")
