import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

def calculate_psnr(img_orig, img_stego):
    """
    Вычисляет пиковое отношение сигнала к шуму.
    Вход: тензоры PyTorch (B, C, H, W)
    """
    # Переводим в numpy и меняем оси на (H, W, C)
    img_orig = img_orig.detach().cpu().numpy().transpose(0, 2, 3, 1)
    img_stego = img_stego.detach().cpu().numpy().transpose(0, 2, 3, 1)
    
    psnr_values = []
    for i in range(img_orig.shape[0]):
        # data_range=1.0 так как тензоры обычно нормализованы [0, 1]
        val = psnr_metric(img_orig[i], img_stego[i], data_range=1.0)
        psnr_values.append(val)
    
    return np.mean(psnr_values)

def calculate_ssim(img_orig, img_stego):
    """
    Вычисляет индекс структурного сходства.
    """
    img_orig = img_orig.detach().cpu().numpy().transpose(0, 2, 3, 1)
    img_stego = img_stego.detach().cpu().numpy().transpose(0, 2, 3, 1)
    
    ssim_values = []
    for i in range(img_orig.shape[0]):
        # Для цветных изображений ставим channel_axis=-1
        val = ssim_metric(img_orig[i], img_stego[i], 
                          data_range=1.0, channel_axis=-1)
        ssim_values.append(val)
    
    return np.mean(ssim_values)

def calculate_ber(binary_orig, binary_decoded):
    """
    Bit Error Rate: отношение ошибочных битов к общему количеству.
    binary_orig: исходные биты (0 или 1)
    binary_decoded: предсказанные логиты или вероятности
    """
    # Превращаем предсказания в жесткие биты (0 или 1)
    if torch.is_tensor(binary_decoded):
        # Если это логиты, применяем сигмоиду и порог 0.5
        pred_bits = (torch.sigmoid(binary_decoded) > 0.5).float()
    else:
        pred_bits = binary_decoded

    # Считаем количество несовпадающих элементов
    errors = torch.sum(binary_orig != pred_bits).item()
    total_bits = binary_orig.numel()
    
    return errors / total_bits