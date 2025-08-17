import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import LandmarkDataset
from model import LandmarkModel  # Import the model from model.py

def evaluate(model, dataloader, device, threshold=5.0):
    """
    Evaluates the model on the given dataloader.
    For each image, computes the mean Euclidean distance between predicted and ground truth landmarks.
    Then counts an image as 'accurate' if its mean error is below the threshold.
    Returns the average error and overall accuracy (as a fraction).
    """
    model.eval()
    total_samples = 0
    total_correct = 0
    total_error = 0.0

    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)  # preds shape: [batch, 136]
            
            # Reshape predictions and targets to (batch, 68, 2)
            preds = preds.view(-1, 68, 2)
            targets = targets.view(-1, 68, 2)
            
            # Compute Euclidean distance per landmark for each image and then average per image.
            error_per_sample = torch.mean(torch.norm(preds - targets, dim=2), dim=1)
            
            # Count how many images have an average error below the threshold.
            correct = (error_per_sample < threshold).sum().item()
            total_correct += correct
            total_samples += images.size(0)
            total_error += error_per_sample.sum().item()
    
    avg_error = total_error / total_samples
    accuracy = total_correct / total_samples
    return avg_error, accuracy

def main():
    # Device configuration: use GPU if available, otherwise CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create the dataset and dataloader.
    dataset = LandmarkDataset("data/annotations/landmarks.csv", "data/images")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Instantiate the model and move it to the device.
    model = LandmarkModel().to(device)
    
    # Set up optimizer and loss function.
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    
    num_epochs = 20
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass.
            preds = model(images)
            loss = loss_fn(preds, targets)
            
            # Backward pass and optimization.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Accumulate loss for reporting.
            epoch_loss += loss.item() * images.size(0)
        
        # Average loss over the epoch.
        epoch_loss /= len(dataset)
        print(f"Epoch {epoch+1} | Loss: {epoch_loss:.4f}")
    
    # Save the trained model weights.
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/landmark_predictor.pth")
    print("Model saved to models/landmark_predictor.pth")
    
    # Evaluate the model on the training dataset (or a validation dataset if available).
    avg_error, accuracy = evaluate(model, dataloader, device, threshold=5.0)
    print(f"Overall Average Error: {avg_error:.4f} pixels")
    print(f"Overall Accuracy: {accuracy*100:.2f}% (images with mean error < 5 pixels)")

if __name__ == "__main__":
    main()
