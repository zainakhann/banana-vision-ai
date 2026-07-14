import matplotlib.pyplot as plt
import os
import random
from PIL import Image

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset\train\rotten"

filenames = os.listdir(dataset_path)
sample = random.sample(filenames, 12)

fig, axes = plt.subplots(3, 4, figsize=(12, 9))
axes = axes.flatten()

for i, filename in enumerate(sample):
    img_path = os.path.join(dataset_path, filename)
    img = Image.open(img_path)
    axes[i].imshow(img)
    axes[i].axis("off")
    axes[i].set_title(filename, fontsize=8)

plt.tight_layout()
plt.savefig("notebooks/rotten_random_check.png")
plt.show()