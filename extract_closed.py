import os
import tarfile
import csv
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "rt_bene_s000")
TAR_FILE = os.path.join(DATA_DIR, "s000_noglasses_eyes.tar")
CSV_FILE = os.path.join(DATA_DIR, "s000_blink_labels.csv")

OUTPUT_DIR = os.path.join(BASE_DIR,"webcam_dataset","RT_BENE_CLOSED")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Read CSV labels
closed_names = set()

with open(CSV_FILE, "r") as file:
    reader = csv.reader(file)

    for row in reader:
        if len(row) >= 2:
            filename = row[0].strip()

            try:
                label = float(row[1])
            except ValueError:
                continue

            if label == 1.0:
                closed_names.add(filename)

print("Closed labels found:", len(closed_names))

# Extract only closed images
copied = 0

with tarfile.open(TAR_FILE, "r") as tar:
    for member in tar.getmembers():

        filename = os.path.basename(member.name)

        if filename in closed_names and member.isfile():

            source = tar.extractfile(member)

            if source:
                destination = os.path.join(OUTPUT_DIR, filename)

                with source, open(destination, "wb") as output:
                    shutil.copyfileobj(source, output)

                copied += 1

print("New CLOSED images copied:", copied)
print("DONE!")