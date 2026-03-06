import torch
import torch.nn as nn
import torch.nn.functional as F

class StegoNoise(nn.Module):
    """
    Слой шума, который имитирует различные искажения.
    Помогает Декодеру стать устойчивым к реальным атакам.
    """
    def __init__(self, device):
        super(StegoNoise, self).__init__()
        self.device = device

    def forward(self, noised_image):
        # 1. Добавляем небольшой Гауссов шум (имитация сенсора камеры)
        noise = torch.randn_like(noised_image) * 0.01
        noised_image = noised_image + noise

        # 2. Имитация JPEG-сжатия (упрощенная дифференцируемая версия через размытие)
        # В полноценных работах используют дифференцируемый DCT, 
        # но для ВКР часто достаточно комбинации Blur + Quantization-noise
        if torch.rand(1) > 0.5:
            # Случайное небольшое размытие
            kernel_size = 3
            noised_image = F.avg_pool2d(noised_image, kernel_size, stride=1, padding=1)

        # 3. Квантование (Round-off approximation)
        # Вместо жесткого округления добавляем шум в диапазоне 1/255
        noised_image = noised_image + (torch.rand_like(noised_image) - 0.5) / 255.0

        return torch.clamp(noised_image, 0, 1)