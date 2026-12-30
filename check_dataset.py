import os

dataset_path = "dataset"

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()} DATASET")

    for state in ["awake", "sleepy"]:
        folder = os.path.join(dataset_path, split, state)

        if os.path.exists(folder):
            images = [
                f for f in os.listdir(folder)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
            ]
            print(f"{state}: {len(images)} images")
        else:
            print(f"{state}: Folder not found!")