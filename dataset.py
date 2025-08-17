import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import os

class LandmarkDataset(Dataset):
    def __init__(self, csv_file, img_dir="data/images"):
        self.data = pd.read_csv(csv_file, header=None)
        self.img_dir = img_dir
        self.transform = transforms.Compose([
            transforms.Resize((96, 96)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # Read the CSV row: first column is image filename; the others are landmark coordinates.
        row = self.data.iloc[idx]
        img_name = row[0]
        full_path = os.path.join(self.img_dir, img_name)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Image not found: {full_path}")
        image = Image.open(full_path).convert("RGB")
        image = self.transform(image)
        # Convert landmarks to a tensor and normalize (assuming a 96x96 image for training)
        landmarks = torch.tensor(row[1:].values.astype('float32')).view(-1, 2)
        landmarks = landmarks / 96.0  # Normalize for training consistency
        return image, landmarks.view(-1)
