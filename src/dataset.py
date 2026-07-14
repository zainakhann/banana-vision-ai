from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from img_transforms import train_transforms, val_test_transforms

DATASET_PATH = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset"

train_dataset = ImageFolder(root=f"{DATASET_PATH}\\train", transform=train_transforms)
val_dataset = ImageFolder(root=f"{DATASET_PATH}\\valid", transform=val_test_transforms)
test_dataset = ImageFolder(root=f"{DATASET_PATH}\\test", transform=val_test_transforms)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

if __name__ == "__main__":
    print("Classes found:", train_dataset.classes)
    print("Class to index mapping:", train_dataset.class_to_idx)
    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")