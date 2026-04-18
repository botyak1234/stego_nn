import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

# ИМПОРТЫ МОДЕЛЕЙ (Убедись, что тут те классы, на которых ты обучал)
from models.encoder import ImprovedEncoder
from models.decoder import ImprovedDecoder

def text_to_tensor(text, size=(128, 128)):
    # Конвертируем текст в биты
    bits = []
    for char in text:
        bin_char = bin(ord(char))[2:].zfill(8)
        bits.extend([int(b) for b in bin_char])
    
    # Дополняем нулями до нужного размера
    max_bits = size[0] * size[1]
    if len(bits) > max_bits:
        bits = bits[:max_bits]
    else:
        bits.extend([0] * (max_bits - len(bits)))
        
    return torch.tensor(bits).float().view(1, 1, size[0], size[1])

def tensor_to_text(tensor):
    # Извлекаем биты (если значение > 0.5, то это 1, иначе 0)
    # Обязательно используем Sigmoid, так как обучали через BCEWithLogitsLoss
    bits = (torch.sigmoid(tensor).squeeze() > 0.5).int().cpu().numpy().flatten()
    
    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) < 8:
            break
        char_code = int("".join(str(b) for b in byte), 2)
        if char_code == 0: # Останавливаемся, если пошли нули (конец сообщения)
            break
        # Оставляем только читаемые символы ASCII и Кириллицу
        if 32 <= char_code <= 126 or 1040 <= char_code <= 1103:
            chars.append(chr(char_code))
    return "".join(chars)

def run_test(image_path, secret_text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Загрузка и подготовка моделей
    encoder = ImprovedEncoder(data_depth=1).to(device)
    decoder = ImprovedDecoder(data_depth=1).to(device)
    
    if os.path.exists('steganogan_encoder.pth'):
        encoder.load_state_dict(torch.load('steganogan_encoder.pth', map_location=device))
        decoder.load_state_dict(torch.load('steganogan_decoder.pth', map_location=device))
        print("✅ Веса успешно загружены!")
    else:
        print("❌ ВНИМАНИЕ: Файлы весов не найдены! Модели пустые.")
        return

    # ВАЖНО: Переводим в режим оценки (выключает случайности BatchNorm и Dropout)
    encoder.eval()
    decoder.eval()

    # 2. Подготовка картинки и текста
    img_pil = Image.open(image_path).convert('RGB').resize((128, 128))
    cover_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(device)
    secret_tensor = text_to_tensor(secret_text).to(device)
    
    with torch.no_grad(): # ВАЖНО: выключаем градиенты для теста
        # Прячем данные
        stego_tensor = encoder(cover_tensor, secret_tensor)
        
        # ТЕСТ 1: Идеальные условия (прямо из памяти GPU)
        decoded_ideal = decoder(stego_tensor)
        print(f"\n🧠 Текст ДО сохранения: '{tensor_to_text(decoded_ideal)}'")
        
    # 3. Сохранение файла (Симуляция реального мира)
    # Умножаем на 255 и переводим в байты
    stego_np = (stego_tensor.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    Image.fromarray(stego_np).save('stego_output.png') # ТОЛЬКО PNG!
    
    # 4. ТЕСТ 2: Чтение из файла
    loaded_img = Image.open('stego_output.png').convert('RGB')
    loaded_tensor = transforms.ToTensor()(loaded_img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        decoded_real = decoder(loaded_tensor)
        print(f"💾 Текст ПОСЛЕ сохранения: '{tensor_to_text(decoded_real)}'\n")

    # 5. Визуализация разницы (Считаем в float, чтобы не было черных экранов)
    cover_np_float = cover_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    stego_np_float = stego_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    
    # Считаем разницу математически
    diff = np.abs(stego_np_float - cover_np_float) * 20
    diff = np.clip(diff, 0, 1)

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(cover_np_float)
    ax[0].set_title("Оригинал")
    ax[0].axis('off')
    
    ax[1].imshow(stego_np_float)
    ax[1].set_title("Стего (PNG)")
    ax[1].axis('off')
    
    ax[2].imshow(diff)
    ax[2].set_title("Разница (x20)")
    ax[2].axis('off')
    
    plt.show()

if __name__ == "__main__":
    # Замени 'test_image.png' на путь к твоей картинке
    run_test('test.jpg', "Secret Data for Diploma 2026!")