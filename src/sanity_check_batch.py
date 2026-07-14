import matplotlib.pyplot as plt
import numpy as np
from dataset import train_loader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])

images, labels = next(iter(train_loader))

class_names = ['overripe', 'ripe', 'rotten', 'unripe']

fig, axes = plt.subplots(2, 4, figsize=(14, 7))
axes = axes.flatten()

for i in range(8):
    img = images[i].numpy().transpose(1, 2, 0)
    img = (img * IMAGENET_STD) + IMAGENET_MEAN
    img = np.clip(img, 0, 1)
    
    axes[i].imshow(img)
    axes[i].set_title(class_names[labels[i]])
    axes[i].axis("off")

plt.tight_layout()
plt.savefig("notebooks/batch_sanity_check.png")
plt.show()