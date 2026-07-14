import os
from PIL import Image

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset"

corrupt_files = []

for root, dirs, files in os.walk(dataset_path):
    for filename in files:
        file_path = os.path.join(root, filename)
        try:
            img = Image.open(file_path)
            img.verify()
        except Exception as e:
            corrupt_files.append(file_path)

print(f"\nTotal corrupt files found: {len(corrupt_files)}")
for f in corrupt_files:
    print(f)