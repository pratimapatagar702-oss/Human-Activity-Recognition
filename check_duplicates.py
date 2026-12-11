
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path("Combined_HAR_Dataset_v2")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def get_hash(path):
    h = hashlib.md5()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()

def collect_hashes(split):

    files = [
        p for p in (ROOT / split).rglob("*")
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    hashes = set()

    print(f"\nChecking {split}: {len(files)} images")

    with ThreadPoolExecutor(max_workers=4) as executor:

        futures = {
            executor.submit(get_hash, path): path
            for path in files
        }

        for count, future in enumerate(as_completed(futures), start=1):

            hashes.add(future.result())

            if count % 200 == 0 or count == len(files):
                print(f"{split}: {count}/{len(files)} checked")

    return hashes

train = collect_hashes("train")
valid = collect_hashes("valid")
test = collect_hashes("test")

print("\n========== DUPLICATE RESULTS ==========")

print("Train vs Valid:", len(train & valid))
print("Train vs Test:", len(train & test))
print("Valid vs Test:", len(valid & test))

print("\nDuplicate checking completed!")
