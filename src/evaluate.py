import torch
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from model import build_model
from dataset import test_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model(num_classes=4, freeze_backbone=True)
model.load_state_dict(torch.load("models/banana_classifier.pth"))
model = model.to(device)
model.eval()

class_names = ['overripe', 'ripe', 'rotten', 'unripe']

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds, target_names=class_names))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Test Set')
plt.savefig("notebooks/confusion_matrix.png")
plt.show()