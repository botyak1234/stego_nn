import torch
import torch.nn as nn

class BasicEncoder(nn.Module):
    def __init__(self, data_depth, hidden_size=32):
        """
        data_depth: количество бит на пиксель (или каналов данных), которые мы прячем.
        hidden_size: размер скрытых слоев (количество фильтров).
        """
        super(BasicEncoder, self).__init__()
        
        # Вход: 3 канала (RGB) + data_depth (каналы данных)
        self.conv1 = nn.Sequential(
            nn.Conv2d(3 + data_depth, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(inplace=True)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(inplace=True)
        )
        
        # Финальный слой возвращает 3 канала (RGB)
        # Мы не используем Tanh/Sigmoid здесь, если нормализация делается снаружи,
        # но для стабильности часто ставят Tanh, чтобы выход был в [-1, 1] или Sigmoid [0, 1]
        self.final_conv = nn.Conv2d(hidden_size, 3, kernel_size=3, padding=1)

    def forward(self, image, data):
        """
        image: (batch_size, 3, H, W)
        data: (batch_size, data_depth, H, W) - данные растянутые под размер картинки
        """
        # 1. Объединяем изображение и данные (Concatenation)
        x = torch.cat([image, data], dim=1)
        
        # 2. Прогоняем через свертки
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.final_conv(x)
        
        return x