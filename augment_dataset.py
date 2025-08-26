import os
import json
from PIL import Image
import torchvision.transforms as transforms
from utils import load_image

def create_augmentation_transforms():
    """Create multiple specific augmentation transforms"""
    
    # Base transform (no augmentation)
    base_transform = transforms.Compose([
        transforms.Resize((224, 224))
    ])
    
    # Different augmentation combinations
    augment_transforms = {
        'original': base_transform,
        'hflip': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=1.0)
        ]),
        'rotation_10': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(degrees=10)
        ]),
        'rotation_neg10': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(degrees=(-10, -10))
        ]),
        'brightness_up': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=0.2)
        ]),
        'brightness_down': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(brightness=(0.85, 0.85))  # Darker images by reducing brightness to 85%
        ]),
        'contrast': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ColorJitter(contrast=0.2)
        ])
    }
    
    return augment_transforms

def augment_and_save_dataset():
    """Create and save augmented dataset"""
    
    # Load original dataset
    with open('dataset.json', 'r') as f:
        data = json.load(f)
    
    # Create augmented dataset directory
    aug_dataset_dir = "augmented_dataset"
    os.makedirs(aug_dataset_dir, exist_ok=True)
    os.makedirs(f"{aug_dataset_dir}/good", exist_ok=True)
    os.makedirs(f"{aug_dataset_dir}/defect", exist_ok=True)
    
    # Get transforms
    transforms_dict = create_augmentation_transforms()
    
    new_dataset = {'dataset': {'good': [], 'defect': []}}
    
    # Process good images
    print("Augmenting good images...")
    for idx, img_info in enumerate(data['dataset']['good']):
        original_image = load_image(img_info['path'])
        
        for aug_name, transform in transforms_dict.items():
            # Apply transform
            augmented_image = transform(original_image)
            
            # Save augmented image
            new_filename = f"good_{idx:03d}_{aug_name}.jpg"
            save_path = os.path.join(aug_dataset_dir, "good", new_filename)
            augmented_image.save(save_path)
            
            # Add to new dataset structure
            new_dataset['dataset']['good'].append({
                'filename': new_filename,
                'path': save_path,
                'label': 'good',
                'original_file': img_info['filename'],
                'augmentation': aug_name
            })
    
    # Process defect images
    print("Augmenting defect images...")
    for idx, img_info in enumerate(data['dataset']['defect']):
        original_image = load_image(img_info['path'])
        
        for aug_name, transform in transforms_dict.items():
            # Apply transform
            augmented_image = transform(original_image)
            
            # Save augmented image
            new_filename = f"defect_{idx:03d}_{img_info['type']}_{aug_name}.jpg"
            save_path = os.path.join(aug_dataset_dir, "defect", new_filename)
            augmented_image.save(save_path)
            
            # Add to new dataset structure
            new_dataset['dataset']['defect'].append({
                'filename': new_filename,
                'path': save_path,
                'label': 'defect',
                'type': img_info['type'],
                'original_file': img_info['filename'],
                'augmentation': aug_name
            })
    
    # Save new dataset structure
    with open('augmented_dataset.json', 'w') as f:
        json.dump(new_dataset, f, indent=2)
    
    print(f"Original dataset: {len(data['dataset']['good'])} good + {len(data['dataset']['defect'])} defect")
    print(f"Augmented dataset: {len(new_dataset['dataset']['good'])} good + {len(new_dataset['dataset']['defect'])} defect")
    
    return new_dataset

if __name__ == "__main__":
    augmented_data = augment_and_save_dataset()
