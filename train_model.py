
import os
import json
import pandas as pd
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split

# Paths
DATASET_DIR = "Human Action Recognition"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
CSV_PATH = os.path.join(DATASET_DIR, "Training_set.csv")

# Settings
IMG_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 5

# Read CSV
df = pd.read_csv(CSV_PATH)

# Encode activity labels
class_names = sorted(df["label"].unique())
class_to_index = {name: i for i, name in enumerate(class_names)}

df["label_id"] = df["label"].map(class_to_index)
df["image_path"] = df["filename"].apply(
    lambda name: os.path.join(TRAIN_DIR, name)
)

# Split training and validation data
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label_id"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Activities:", len(class_names))

# Image loading
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)
    return image, label

def make_dataset(dataframe, training=False):
    paths = dataframe["image_path"].values
    labels = dataframe["label_id"].values

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(1000)

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

# MobileNetV2 base model
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Classification model
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Save model and class names
os.makedirs("models", exist_ok=True)

model.save("models/har_image_model.keras")

with open("models/class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nTraining completed!")
print("Model saved successfully!")
print("Class names saved successfully!")
