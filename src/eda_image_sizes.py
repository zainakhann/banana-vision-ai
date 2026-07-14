import os
from PIL import Image
from collections import Counter

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset\train"

classes = ["unripe", "ripe", "overripe", "rotten"]
sizes = []

for cls in classes:
    class_path = os.path.join(dataset_path, cls)
    for filename in os.listdir(class_path):
        img_path = os.path.join(class_path, filename)
        with Image.open(img_path) as img:
            sizes.append(img.size)

size_counts = Counter(sizes)
print("Most common image sizes:")
for size, count in size_counts.most_common(10):
    print(f"{size}: {count} images")

print(f"\nTotal unique sizes found: {len(size_counts)}")