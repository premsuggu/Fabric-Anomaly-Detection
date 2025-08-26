import os
import json

# Dataset paths
data_dir = r"C:/Users/suggu/Projects/image classification/dataset"
non_defect_path = os.path.join(data_dir, "non_defect")
defect_path = os.path.join(data_dir, "defect")

# Get defect types
defect_types = [folder for folder in os.listdir(defect_path) 
                if os.path.isdir(os.path.join(defect_path, folder))]

# Load good images
good_images = []
for file in os.listdir(non_defect_path):
    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
        good_images.append({
            'filename': file,
            'path': os.path.join(non_defect_path, file),
            'label': 'good'
        })

# Load defect images
defect_images = []
for defect_type in defect_types:
    defect_type_path = os.path.join(defect_path, defect_type)
    for file in os.listdir(defect_type_path):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            defect_images.append({
                'filename': file,
                'path': os.path.join(defect_type_path, file),
                'label': 'defect',
                'type': defect_type
            })

# Dataset structure
dataset = {
    'good': good_images,
    'defect': defect_images,
    'stats': {
        'total': len(good_images) + len(defect_images),
        'good_count': len(good_images),
        'defect_count': len(defect_images),
        'defect_types': {dt: len([d for d in defect_images if d['type'] == dt]) 
                        for dt in defect_types}
    }
}

# Train/validation split
train_good = good_images[:40]
val_good = good_images[40:]
train_defect = defect_images[:6]
val_defect = defect_images[6:]

splits = {
    'train': train_good + train_defect,
    'val': val_good + val_defect
}

# Print summary
print("FABRIC DATASET")
print(f"Total: {dataset['stats']['total']} images")
print(f"Good: {dataset['stats']['good_count']} | Defect: {dataset['stats']['defect_count']}")
print(f"Defect types: {dataset['stats']['defect_types']}")
print(f"Train: {len(splits['train'])} | Val: {len(splits['val'])}")

# Save dataset
with open("dataset.json", 'w') as f:
    json.dump({'dataset': dataset, 'splits': splits}, f, indent=2)

print("Dataset saved to dataset.json")
