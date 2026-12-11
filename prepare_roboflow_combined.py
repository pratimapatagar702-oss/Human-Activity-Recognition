
import shutil
from pathlib import Path

# ---------------- PATHS ----------------

OLD_DATASET = Path("Combined_HAR_Dataset/train")

ROBOFLOW_DATASET = Path(
    r"C:\Users\USER\Downloads\Human Action Recognition.v3i.folder"
)

OUTPUT_DATASET = Path("Combined_HAR_Dataset_v2")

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

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def copy_images(source, destination, prefix):

    destination.mkdir(parents=True, exist_ok=True)

    files = [
        file for file in source.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    ]

    for number, file in enumerate(files, start=1):

        new_name = f"{prefix}_{number:05d}{file.suffix.lower()}"

        shutil.copy2(
            file,
            destination / new_name
        )

    return len(files)


# ---------------- CHECK SOURCE FOLDERS ----------------

if not OLD_DATASET.exists():
    raise FileNotFoundError(
        f"Old dataset not found: {OLD_DATASET}"
    )

for split in ["train", "valid", "test"]:
    if not (ROBOFLOW_DATASET / split).exists():
        raise FileNotFoundError(
            f"Roboflow {split} folder not found"
        )


# ---------------- CREATE NEW DATASET ----------------

print("\nPreparing new combined dataset...\n")

for activity in ACTIVITIES:

    print(f"Processing: {activity}")

    # Training: old dataset + Roboflow training images
    old_folder = OLD_DATASET / activity
    new_train_folder = ROBOFLOW_DATASET / "train" / activity

    if not old_folder.exists():
        raise FileNotFoundError(f"Missing old class: {activity}")

    if not new_train_folder.exists():
        raise FileNotFoundError(f"Missing Roboflow train class: {activity}")

    train_output = OUTPUT_DATASET / "train" / activity

    old_count = copy_images(
        old_folder,
        train_output,
        "old"
    )

    roboflow_train_count = copy_images(
        new_train_folder,
        train_output,
        "roboflow_train"
    )

    # Validation: Roboflow validation images only
    valid_count = copy_images(
        ROBOFLOW_DATASET / "valid" / activity,
        OUTPUT_DATASET / "valid" / activity,
        "roboflow_valid"
    )

    # Test: Roboflow test images only
    test_count = copy_images(
        ROBOFLOW_DATASET / "test" / activity,
        OUTPUT_DATASET / "test" / activity,
        "roboflow_test"
    )

    print(
        f"  Old train: {old_count} | "
        f"New train: {roboflow_train_count} | "
        f"Validation: {valid_count} | "
        f"Test: {test_count}"
    )


# ---------------- FINAL SUMMARY ----------------

print("\nDATASET PREPARATION COMPLETED!")

for split in ["train", "valid", "test"]:

    total = 0

    for activity in ACTIVITIES:

        folder = OUTPUT_DATASET / split / activity

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total += count

    print(f"{split.upper()} total: {total}")

print("\nNew dataset location:", OUTPUT_DATASET.resolve())
print("Number of activities:", len(ACTIVITIES))
