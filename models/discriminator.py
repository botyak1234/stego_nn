import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

class ImprovedDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        def block(in_c, out_c, stride=2):
            return nn.Sequential(
                spectral_norm(nn.Conv2d(in_c, out_c, 4, stride, 1)),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.model = nn.Sequential(
            block(3, 64),
            block(64, 128),
            block(128, 256),
            block(256, 512, stride=1),

            nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, x):
        return self.model(x)