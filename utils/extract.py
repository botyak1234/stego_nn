import torch
from torchvision import transforms
from PIL import Image
from models.decoder import BasicDecoder
from utils.embed import bits_to_text

def extract_message(image_path, decoder_weights_path, max_chars=100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = 128
    depth = 1

    # 1. Инициализация и загрузка весов декодера
    decoder = BasicDecoder(data_depth=depth).to(device)
    try:
        decoder.load_state_dict(torch.load(decoder_weights_path, map_location=device))
        decoder.eval()
    except FileNotFoundError:
        print(f"Ошибка: Файл весов {decoder_weights_path} не найден!")
        return

    # 2. Подготовка стего-изображения
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    
    try:
        stego_img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Ошибка загрузки изображения: {e}")
        return

    stego_tensor = transform(stego_img).unsqueeze(0).to(device)

    # 3. Извлечение данных (Экстракция)
    with torch.no_grad():
        extracted_data = decoder(stego_tensor)
        
        # Переводим тензор в плоский массив битов
        flat_extracted = extracted_data.view(-1).cpu().numpy()
        
        # Рассчитываем, сколько битов нам нужно для max_chars (1 символ = 8 бит)
        bits_to_read = max_chars * 8
        if bits_to_read > len(flat_extracted):
            bits_to_read = len(flat_extracted)
            
        # 4. Перевод битов обратно в текст
        decoded_text = bits_to_text(flat_extracted[:bits_to_read])

    print("\n--- Результат извлечения ---")
    print(f"Извлеченный текст (первые {max_chars} символов):")
    print(decoded_text)
    print("----------------------------\n")

if __name__ == "__main__":
    # Укажите путь к картинке с секретом и путь к весам декодера
    STEGO_IMAGE_PATH = 'result_stego.png' # Замените на вашу картинку
    DECODER_WEIGHTS = 'steganogan_decoder.pth'
    
    extract_message(STEGO_IMAGE_PATH, DECODER_WEIGHTS, max_chars=20)