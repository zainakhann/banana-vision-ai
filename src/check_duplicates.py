import os
import hashlib

dataset_path = r"C:\Users\TECHNEZO\banana-freshness-classifier\data\raw\Banana Ripeness Classification Dataset"

hashes = {}
duplicates = []

for root, dirs, files in os.walk(dataset_path):
    for filename in files:
        file_path = os.path.join(root, filename)
        
        with open(file_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        
        if file_hash in hashes:
            duplicates.append((file_path, hashes[file_hash]))
        else:
            hashes[file_hash] = file_path

print(f"\nTotal duplicate images found: {len(duplicates)}")
for dup, original in duplicates[:20]:
    print(f"DUPLICATE: {dup}\n  matches: {original}\n")