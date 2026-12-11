
import os
import json
import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

IMG_SIZE = 160
BATCH_SIZE = 8

# Load CSV
df = pd.read_csv("Human Action Recognition/Training_set.csv")

class_names = sorted(df["label"].unique())
class_to_index = {name: i for i, name in enumerate(class_names)}

df["label_id"] = df["label"].map(class_to_index)
df["image_path"] = df["filename"].apply(
    lambda name: os.path.join(
        "Human Action Recognition", "train", name
    )
)

# Recreate the same validation split
_, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label_id"]
)

# Load fine-tuned model
model = tf.keras.models.load_model(
    "models/har_image_model_v2.keras"
)
# Prepare validation dataset
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, label

paths = val_df["image_path"].values
labels = val_df["label_id"].values

dataset = tf.data.Dataset.from_tensor_slices(
    (paths, labels)
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=2
)

dataset = dataset.batch(BATCH_SIZE)

# Evaluate all validation images
y_true = labels
probabilities = model.predict(dataset, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

print("\nOVERALL VALIDATION ACCURACY:")
print(np.mean(y_true == y_pred) * 100, "%")

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y_true, y_pred))
