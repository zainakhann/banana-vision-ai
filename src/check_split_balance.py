import os

base_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset"
splits = ["train", "valid", "test"]
classes = ["unripe", "ripe", "overripe", "rotten"]

for split in splits:
    print(f"\n{split.upper()}:")
    total = 0
    counts = {}
    for cls in classes:
        class_path = os.path.join(base_path, split, cls)
        count = len(os.listdir(class_path))
        counts[cls] = count
        total += count
    for cls in classes:
        pct = (counts[cls] / total) * 100
        print(f"  {cls}: {counts[cls]} ({pct:.1f}%)")
    print(f"  Total: {total}")