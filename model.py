import torch.nn as nn

class LandmarkModel(nn.Module):
    def __init__(self):
        super(LandmarkModel, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 32, 3),       # Output: (32, 94, 94)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),        # Output: (32, 47, 47)
            nn.Conv2d(32, 64, 3),      # Output: (64, 45, 45)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),        # Output: (64, 22, 22)
            nn.Flatten(),              # Features = 64 * 22 * 22 = 30816
            nn.Linear(64 * 22 * 22, 512),
            nn.ReLU(),
            nn.Linear(512, 68 * 2)     # 68 facial landmarks (x, y) → 136 outputs
        )

    def forward(self, x):
        return self.model(x)
