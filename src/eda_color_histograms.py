import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset\train"

classes = ["unripe", "ripe", "overripe", "rotten"]
samples_per_class = 100

fig, axes = plt.subplots(1, len(classes), figsize=(20, 4))

for idx, cls in enumerate(classes):
    class_path = os.path.join(dataset_path, cls)
    filenames = os.listdir(class_path)[:samples_per_class]
    
    all_pixels = []
    for filename in filenames:
        img_path = os.path.join(class_path, filename)
        img = Image.open(img_path).convert("RGB")
        pixels = np.array(img).reshape(-1, 3)
        all_pixels.append(pixels)
    
    all_pixels = np.vstack(all_pixels)
    
    axes[idx].hist(all_pixels[:, 0], bins=50, color="red", alpha=0.5, label="R")
    axes[idx].hist(all_pixels[:, 1], bins=50, color="green", alpha=0.5, label="G")
    axes[idx].hist(all_pixels[:, 2], bins=50, color="blue", alpha=0.5, label="B")
    axes[idx].set_title(cls)
    axes[idx].legend()

plt.tight_layout()
plt.savefig("notebooks/color_histograms.png")
plt.show()