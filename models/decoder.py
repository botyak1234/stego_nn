import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
# 🔥 CHANNEL ATTENTION (SE block)
# =====================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


# =====================================================
# 🔥 SPATIAL ATTENTION
# =====================================================
class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maxv, _ = torch.max(x, dim=1, keepdim=True)

        attn = torch.cat([avg, maxv], dim=1)
        attn = torch.sigmoid(self.conv(attn))

        return x * attn


# =====================================================
# 🔥 RES BLOCK + ATTENTION
# =====================================================
class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels)
        )

        self.se = SEBlock(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        out = x + self.conv(x)
        out = self.se(out)
        out = self.sa(out)
        return out


# =====================================================
# 🚀 IMPROVED DECODER
# =====================================================
class ImprovedDecoder(nn.Module):
    def __init__(self, data_depth=3, hidden=64):
        super().__init__()

        self.initial = nn.Conv2d(3, hidden, 3, padding=1)

        self.blocks = nn.Sequential(
            AttentionBlock(hidden),
            AttentionBlock(hidden),
            AttentionBlock(hidden),
            AttentionBlock(hidden),
        )

        self.final = nn.Conv2d(hidden, data_depth, 1)

    def forward(self, x):
        x = F.relu(self.initial(x))
        x = self.blocks(x)
        return self.final(x)