
import os
import json
import tensorflow as tf
import pandas as pd

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# Settings
IMG_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 10

DATASET_DIR = "Combined_HAR_Dataset/train"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# Activity names
class_names = sorted([
    folder for folder in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, folder))
])

print("Activities:", class_names)
print("Number of activities:", len(class_names))

# Collect image paths and labels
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

# Split into training and validation
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# Load and preprocess images
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = preprocess_input(image)

    return image, label

# Data augmentation
augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10)
])

def make_dataset(dataframe, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((
        dataframe["image_path"].values,
        dataframe["label"].values
    ))

    if training:
        dataset = dataset.shuffle(2000)

    dataset = dataset.map(
        load_image,
        num_parallel_calls=2
    )

    if training:
        dataset = dataset.map(
            lambda image, label:
            (augmentation(image, training=True), label),
            num_parallel_calls=2
        )

    return dataset.batch(BATCH_SIZE).prefetch(2)

train_ds = make_dataset(train_df, training=True)
val_ds = make_dataset(val_df)

# Build MobileNetV2
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save best model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "models/har_combined_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max"
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

# Save final model and class names
model.save("models/har_combined_final.keras")

with open("models/har_combined_class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("\nCombined dataset training completed!")
print("Best model: models/har_combined_best.keras")
print("Final model: models/har_combined_final.keras")
print("Class names saved successfully!")
