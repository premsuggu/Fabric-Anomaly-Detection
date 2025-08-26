import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from fable_model import FABLEModel
from utils import batch_l2_normed_loss, load_good_samples, preprocess_image
import os

class GoodFabricDataset(Dataset):           # Dataset class for good fabric samples only
    def __init__(self, img_paths):
        self.img_paths = img_paths

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # Remove batch dimension added by preprocess_image
        return preprocess_image(self.img_paths[idx]).squeeze(0)

def total_loss(outputs):                    # Calculate combined loss from all teacher-student pairs
    loss = 0.
    # ResNet branch losses (3 layers)
    for s, t in zip(outputs["student_resnet"], outputs["teacher_resnet"]):
        loss += batch_l2_normed_loss(s, t)
    # EfficientNet branch losses (2 blocks)
    for s, t in zip(outputs["student_effnet"], outputs["teacher_effnet"]):
        loss += batch_l2_normed_loss(s, t)
    # Average across all 5 comparison points
    return loss / 5.

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load training and validation datasets
    train_imgs = load_good_samples("augmented_dataset.json")  # Augmented samples for training
    val_imgs = load_good_samples("dataset.json")  # Original samples for validation

    train_set = GoodFabricDataset(train_imgs)
    val_set = GoodFabricDataset(val_imgs)
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=8)

    # Initialize model and optimizer
    model = FABLEModel().to(device)
    # Only optimize student parameters (teachers are frozen)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    
    # Training configuration
    best_val = float('inf')
    epochs = 40
    patience = 8  # Stop if no improvement for 8 epochs
    patience_counter = 0
    min_delta = 1e-6  # Minimum improvement threshold

    for epoch in range(epochs):
        # Training phase
        model.train()
        total_train_loss = 0.
        for img in train_loader:
            img = img.to(device)
            outputs = model(img)
            loss = total_loss(outputs)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * img.size(0)
        total_train_loss /= len(train_loader.dataset)

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_loss = 0.
            for img in val_loader:
                img = img.to(device)
                outputs = model(img)
                val_loss += total_loss(outputs).item() * img.size(0)
            val_loss /= len(val_loader.dataset)
            
            # Check if validation improved
            if val_loss < best_val - min_delta:
                torch.save(model.state_dict(), "best_fable_model.pth")
                best_val = val_loss
                patience_counter = 0
                status = "improved"
            else:
                patience_counter += 1
                status = "no change"
                
        print(f"Epoch {epoch+1:2d} | Train: {total_train_loss:.5f} | Val: {val_loss:.5f} | Best: {best_val:.5f} | {status} | Wait: {patience_counter}/{patience}")
        
        # Check early stopping condition
        if patience_counter >= patience:
            print(f"\nTraining stopped early after {epoch+1} epochs (no improvement for {patience} epochs)")
            print(f"Best validation loss: {best_val:.5f}")
            break
    
    # Training summary
    if patience_counter < patience:
        print(f"\nTraining completed after {epochs} epochs")
    print(f"Final best validation loss: {best_val:.5f}")
    print("Model saved as 'best_fable_model.pth'")

if __name__ == "__main__":
    main()
