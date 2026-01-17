import torch
import torch.nn as nn

class BasicDecoder(nn.Module):
    def __init__(self, data_depth, hidden_size=32):
        super(BasicDecoder, self).__init__()
        
        # Вход: только стего-изображение (3 канала)
        self.layers = nn.Sequential(
            nn.Conv2d(3, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.LeakyReLU(inplace=True),
            
            nn.Conv2d(hidden_size, hidden_size * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size * 2),
            nn.LeakyReLU(inplace=True),
            
            nn.Conv2d(hidden_size * 2, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.LeakyReLU(inplace=True),
            
            # Выход: количество каналов равно количеству бит данных
            nn.Conv2d(hidden_size, data_depth, kernel_size=3, padding=1)
        )

    def forward(self, image):
        x = self.layers(image)
        return x 
        # Примечание: Мы не ставим здесь Sigmoid, так как удобнее использовать
        # BCEWithLogitsLoss в процессе обучения (это стабильнее).
        # При реальном использовании (inference) нужно будет применить sigmoid(x) > 0.5