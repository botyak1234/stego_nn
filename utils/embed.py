import torch
import numpy as np

def text_to_bits(text):
    bits = []
    for char in text:
        bin_char = bin(ord(char))[2:].zfill(8)
        bits.extend([int(b) for b in bin_char])
    return torch.FloatTensor(bits)

def bits_to_text(bits):
    # ВАЖНО: Если на входе логиты, то > 0. Если после Сигмоиды, то > 0.5
    # Для надежности используем 0, так как в модели нет Sigmoid
    bits = (bits > 0).astype(int) 
    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) < 8: break
        char_code = int("".join(map(str, byte)), 2)
        if char_code == 0: break # Конец строки
        chars.append(chr(char_code))
    return "".join(chars)

def prepare_data_tensor(text, image_size, data_depth):
    bits = text_to_bits(text)
    h = w = image_size
    
    # ВАЖНО: Заполняем всё случайными битами 0 и 1, как при обучении
    data_tensor = torch.randint(0, 2, (1, data_depth, h, w)).float()
    
    flat_tensor = data_tensor.view(-1)
    if len(bits) > len(flat_tensor):
        raise ValueError("Сообщение слишком длинное")
        
    # Записываем биты сообщения поверх шума
    for i, bit in enumerate(bits):
        flat_tensor[i] = bit
        
    return data_tensor, len(bits)