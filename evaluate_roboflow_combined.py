
import os
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_DIR = os.path.join(
    BASE_DIR, "Combined_HAR_Dataset_v2", "test"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "har_roboflow_combined_best.keras"
)

IMG_SIZE = (160, 160)
BATCH_SIZE = 16

print("Loading best trained model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Loading test dataset...")

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

class_names = test_ds.class_names

def prepare_image(image, label):
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    return image, label

test_ds = test_ds.map(
    prepare_image,
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

print("\nEvaluating model...")

loss, accuracy = model.evaluate(test_ds, verbose=1)

print("\nTEST RESULTS")
print("-------------------------")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds, verbose=1)
y_pred = np.argmax(predictions, axis=1)

print("\nCLASSIFICATION REPORT")
print("-------------------------")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4,
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("-------------------------")
print(confusion_matrix(y_true, y_pred))

print("\nEvaluation completed!")
