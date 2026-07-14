import matplotlib.pyplot as plt
import os
from PIL import Image

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset\train"

classes = ["unripe", "ripe", "overripe", "rotten"]
images_per_class = 4

fig, axes = plt.subplots(len(classes), images_per_class, figsize=(12, 12))

for row, cls in enumerate(classes):
    class_path = os.path.join(dataset_path, cls)
    filenames = os.listdir(class_path)[:images_per_class]

    for col, filename in enumerate(filenames):
        img_path = os.path.join(class_path, filename)
        img = Image.open(img_path)

        axes[row, col].imshow(img)
        axes[row, col].axis("off")
        if col == 0:
            axes[row, col].set_ylabel(cls, fontsize=12)

plt.tight_layout()
plt.savefig("notebooks/sample_grid.png")
plt.show()