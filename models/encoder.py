import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)


class ImprovedEncoder(nn.Module):
    def __init__(self, data_depth=3, hidden=64):
        super().__init__()

        self.initial = nn.Conv2d(3 + data_depth, hidden, 3, padding=1)

        self.res_blocks = nn.Sequential(
            ResidualBlock(hidden),
            ResidualBlock(hidden),
            ResidualBlock(hidden),
            ResidualBlock(hidden),
        )

        self.final = nn.Conv2d(hidden, 3, 1)

    def forward(self, image, data):
        x = torch.cat([image, data], dim=1)

        x = F.relu(self.initial(x))
        x = self.res_blocks(x)

        residual = torch.tanh(self.final(x)) * 0.05  # ↑ увеличили сигнал

        return torch.clamp(image + residual, 0, 1)