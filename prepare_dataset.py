
import os
import pandas as pd

DATASET_DIR = "Human Action Recognition"
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
CSV_PATH = os.path.join(DATASET_DIR, "Training_set.csv")

df = pd.read_csv(CSV_PATH)

missing = []

for _, row in df.iterrows():
    image_path = os.path.join(TRAIN_DIR, row["filename"])

    if not os.path.isfile(image_path):
        missing.append(row["filename"])

print("Total labelled images:", len(df))
print("Total activities:", df["label"].nunique())
print("Missing images:", len(missing))

print("\nActivity names:")
for label in sorted(df["label"].unique()):
    print("-", label)

if missing:
    print("\nFirst missing images:", missing[:10])
else:
    print("\nAll training images are available!")
