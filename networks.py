"""CNN chung cho chữ số (10 lớp) và hình học (3 lớp)."""
import torch
from torch import nn

SHAPE_LABELS = ('Tròn', 'Vuông', 'Tam giác', 'Chữ nhật', 'Khác')


class CNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))
