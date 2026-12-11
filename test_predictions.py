
import os
import json
import pandas as pd
import numpy as np
import tensorflow as tf

from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Load model
model = tf.keras.models.load_model("models/har_image_model.keras")

# Load class names
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

# Load dataset labels
df = pd.read_csv("Human Action Recognition/Training_set.csv")

print("\nTESTING MODEL PREDICTIONS\n")

# Test one image from every activity
for activity in sorted(df["label"].unique()):

    sample = df[df["label"] == activity].iloc[0]
    image_path = os.path.join(
        "Human Action Recognition",
        "train",
        sample["filename"]
    )

    image = Image.open(image_path).convert("RGB")
    image = image.resize((160, 160))

    image_array = np.array(image, dtype=np.float32)
    image_array = preprocess_input(image_array)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    top_indices = np.argsort(predictions)[-3:][::-1]

    print("\nActual activity:", activity)

    for index in top_indices:
        print(
            class_names[index],
            "Confidence:",
            round(float(predictions[index]) * 100, 2),
            "%"
        )
