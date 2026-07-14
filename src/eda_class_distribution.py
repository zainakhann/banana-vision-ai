import matplotlib.pyplot as plt
import os

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset\train" 

classes = ["unripe", "ripe", "overripe", "rotten"]
counts = []

for cls in classes:
    class_path = os.path.join(dataset_path, cls)
    num_images = len(os.listdir(class_path))
    counts.append(num_images)

plt.figure(figsize=(8, 5))
plt.bar(classes, counts, color=["#8BC34A", "#FFC107", "#FF9800", "#795548"])
plt.title("Class Distribution (Train Set)")
plt.xlabel("Class")
plt.ylabel("Number of Images")
plt.savefig("notebooks/class_distribution.png")
plt.show()
