
import os
import json
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 160
BATCH_SIZE = 8
DATASET_DIR = "Combined_HAR_Dataset/train"

# Load activity names
with open("models/har_combined_class_names.json", "r") as f:
    class_names = json.load(f)

# Collect images in the same order as the training script
image_paths = []
labels = []

for index, activity in enumerate(class_names):
    folder = os.path.join(DATASET_DIR, activity)

    for filename in os.listdir(folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_paths.append(os.path.join(folder, filename))
            labels.append(index)

df = pd.DataFrame({
    "image_path": image_paths,
    "label": labels
})

print("Total images:", len(df))

# Recreate validation split
_, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Validation images:", len(val_df))

# Load best model
model = tf.keras.models.load_model(
    "models/har_combined_best.keras"
)

# Load images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, label

dataset = tf.data.Dataset.from_tensor_slices((
    val_df["image_path"].values,
    val_df["label"].values
))

dataset = dataset.map(
    load_image,
    num_parallel_calls=2
)

dataset = dataset.batch(BATCH_SIZE).prefetch(2)

# Predictions
y_true = val_df["label"].values
probabilities = model.predict(dataset, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

# Results
accuracy = np.mean(y_true == y_pred) * 100

print("\nOVERALL VALIDATION ACCURACY:")
print(f"{accuracy:.2f}%")

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_true, y_pred))
