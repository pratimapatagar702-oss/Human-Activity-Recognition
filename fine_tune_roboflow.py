
import os
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "Combined_HAR_Dataset_v2")
MODEL_DIR = os.path.join(BASE, "models")

IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 5
AUTOTUNE = tf.data.AUTOTUNE

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)

print("Loading datasets...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

valid_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA, "valid"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

def prepare(image, label):
    return preprocess_input(tf.cast(image, tf.float32)), label

train_ds = train_ds.map(
    prepare, num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

valid_ds = valid_ds.map(
    prepare, num_parallel_calls=AUTOTUNE
).prefetch(AUTOTUNE)

print("Loading best existing model...")

model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "har_roboflow_combined_best.keras")
)

# Freeze the entire MobileNetV2 base
base_model = model.get_layer("mobilenetv2_1.00_160")
base_model.trainable = False

# Train only the final classification layer
for layer in model.layers:
    if layer.name == "dense":
        layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "har_roboflow_fast_best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )
]

print("Starting faster classifier training...")

model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

model.save(
    os.path.join(MODEL_DIR, "har_roboflow_fast_final.keras")
)

print("Faster training completed!")
