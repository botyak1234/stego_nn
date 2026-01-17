import torch
import numpy as np

def text_to_bits(text):
    """Превращает строку в тензор из битов (0 и 1)"""
    bits = []
    for char in text:
        bin_char = bin(ord(char))[2:].zfill(8) # Каждый символ в 8 бит
        bits.extend([int(b) for b in bin_char])
    return torch.FloatTensor(bits)

def bits_to_text(bits):
    """Превращает тензор/список битов обратно в строку"""
    bits = (bits > 0.5).astype(int) # Порог для бинаризации
    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) < 8: break
        char_code = int("".join(map(str, byte)), 2)
        chars.append(chr(char_code))
    return "".join(chars)

def prepare_data_tensor(text, image_size, data_depth):
    """
    Растягивает биты текста под размер изображения [1, depth, H, W]
    """
    bits = text_to_bits(text)
    
    # Создаем пустой тензор нужного размера
    data_tensor = torch.zeros((1, data_depth, image_size, image_size))
    
    # Заполняем его битами (циклически, если текста мало, или просто по порядку)
    bits_count = len(bits)
    flat_tensor = data_tensor.view(-1)
    
    # Записываем биты в начало тензора
    if bits_count > flat_tensor.size(0):
        raise ValueError("Текст слишком длинный для такого изображения!")
    
    flat_tensor[:bits_count] = bits
    return data_tensor, bits_count


