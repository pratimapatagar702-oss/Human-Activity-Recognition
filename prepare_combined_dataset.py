
import os
import shutil

# Dataset locations
OLD_DATASET = "Human Action Recognition"
NEW_DATASET = r"C:\Users\USER\Downloads\action_net_v1\action_net_v1"

OUTPUT_DATASET = "Combined_HAR_Dataset"

# All 15 activities
ACTIVITIES = [
    "calling",
    "clapping",
    "cycling",
    "dancing",
    "drinking",
    "eating",
    "fighting",
    "hugging",
    "laughing",
    "listening_to_music",
    "running",
    "sitting",
    "sleeping",
    "texting",
    "using_laptop"
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

def copy_images(source, destination):
    os.makedirs(destination, exist_ok=True)

    count = 0

    for filename in os.listdir(source):
        if filename.lower().endswith(IMAGE_EXTENSIONS):
            source_path = os.path.join(source, filename)

            # Unique names prevent overwriting
            new_name = f"new_{count}_{filename}"
            destination_path = os.path.join(destination, new_name)

            shutil.copy2(source_path, destination_path)
            count += 1

    return count


print("Preparing combined dataset...")

for activity in ACTIVITIES:

    print("\nProcessing:", activity)

    output_folder = os.path.join(
        OUTPUT_DATASET, "train", activity
    )

    # Copy existing dataset images
    old_folder = os.path.join(
        OLD_DATASET, "train"
    )

    old_csv = os.path.join(
        OLD_DATASET, "Training_set.csv"
    )

    import pandas as pd
    df = pd.read_csv(old_csv)

    old_files = df[df["label"] == activity]["filename"].tolist()

    old_count = 0

    os.makedirs(output_folder, exist_ok=True)

    for filename in old_files:
        source_path = os.path.join(old_folder, filename)

        if os.path.exists(source_path):
            destination_path = os.path.join(
                output_folder, f"old_{filename}"
            )
            shutil.copy2(source_path, destination_path)
            old_count += 1

    # Copy new dataset images
    new_folder_name = {
    "listening_to_music": "listening-to-music",
    "using_laptop": "using-laptop"
}.get(activity, activity)

    new_folder = os.path.join(
        NEW_DATASET, "train", new_folder_name
    )

    new_count = copy_images(
        new_folder, output_folder
    )

    print("Old images:", old_count)
    print("New images:", new_count)
    print("Total images:", old_count + new_count)

print("\nCombined dataset preparation completed!")
print("Kissing activity excluded.")
print("Listening folder name standardized.")
