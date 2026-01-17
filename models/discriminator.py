import torch
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        
        self.model = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1), # Сжимаем в 2 раза
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1), # Сжимаем в 4 раза
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), # Сжимаем в 8 раз
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Глобальное усреднение (Global Average Pooling) -> сводим к вектору
            nn.AdaptiveAvgPool2d(1), 
            nn.Flatten(),
            nn.Linear(32, 1) 
            # На выходе 1 число (логит). >0 -> Real, <0 -> Fake
        )

    def forward(self, x):
        return self.model(x)