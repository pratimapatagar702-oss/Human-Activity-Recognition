
import os
import pandas as pd
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split

# Settings
IMG_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 5

# Dataset paths
DATASET_DIR = "Human Action Recognition"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
CSV_PATH = os.path.join(DATASET_DIR, "Training_set.csv")

# Load CSV
df = pd.read_csv(CSV_PATH)

class_names = sorted(df["label"].unique())
class_to_index = {
    name: index for index, name in enumerate(class_names)
}

df["label_id"] = df["label"].map(class_to_index)
df["image_path"] = df["filename"].apply(
    lambda name: os.path.join(TRAIN_DIR, name)
)

# Same validation split as before
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label_id"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# Image loading
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, label

# Image augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
])

def make_dataset(dataframe, training=False):
    paths = dataframe["image_path"].values
    labels = dataframe["label_id"].values

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(1000)

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.map(
            lambda image, label: (
                augmentation(image, training=True),
                label
            ),
            num_parallel_calls=2
        )

    return dataset.batch(BATCH_SIZE).prefetch(2)

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

# Load existing model
model = load_model("models/har_image_model.keras")

# Find MobileNetV2
base_model = model.layers[0]

# Unfreeze only the last 20 layers
base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

print("Trainable MobileNetV2 layers:",
      sum(layer.trainable for layer in base_model.layers))

# Compile with a small learning rate
model.compile(
    optimizer=Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Fine-tune
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Save improved model separately
os.makedirs("models", exist_ok=True)

model.save("models/har_image_model_v2.keras")

print("\nFine-tuning completed!")
print("Improved model saved successfully!")
print("Original model is preserved.")
