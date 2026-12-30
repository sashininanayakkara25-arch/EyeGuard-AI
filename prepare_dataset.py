import os
import shutil
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SOURCE_OPEN = os.path.join(BASE_DIR, "webcam_dataset", "OPEN")
SOURCE_CLOSED = os.path.join(BASE_DIR, "webcam_dataset", "CLOSED")

DEST = os.path.join(BASE_DIR, "balanced_dataset")

OPEN_DEST = os.path.join(DEST, "OPEN")
CLOSED_DEST = os.path.join(DEST, "CLOSED")

os.makedirs(OPEN_DEST, exist_ok=True)
os.makedirs(CLOSED_DEST, exist_ok=True)

# Get webcam images only
open_files = [
    f for f in os.listdir(SOURCE_OPEN)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

closed_files = [
    f for f in os.listdir(SOURCE_CLOSED)
    if f.startswith("2026") and f.lower().endswith((".jpg", ".jpeg", ".png"))
]

# Balance both classes
random.seed(42)
count = min(len(open_files), len(closed_files))

selected_open = random.sample(open_files, count)
selected_closed = random.sample(closed_files, count)

# Clear old files in destination folders only
for folder in [OPEN_DEST, CLOSED_DEST]:
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        if os.path.isfile(path):
            os.remove(path)

# Copy selected images
for filename in selected_open:
    shutil.copy2(
        os.path.join(SOURCE_OPEN, filename),
        os.path.join(OPEN_DEST, filename)
    )

for filename in selected_closed:
    shutil.copy2(
        os.path.join(SOURCE_CLOSED, filename),
        os.path.join(CLOSED_DEST, filename)
    )

print("Dataset prepared successfully!")
print("OPEN images:", count)
print("CLOSED images:", count)
print("Total images:", count * 2)