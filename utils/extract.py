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
        
        # Получаем те же индексы, что и при встраивании
        _, _, h, w = stego_tensor.shape
        total_pixels = h * w
        bits_count = max_chars * 8
        
        # Генерируем ту же сетку индексов
        indices = torch.linspace(0, total_pixels - 1, steps=bits_count).long()
        
        flat_extracted = extracted_data.view(-1)
        
        # Выбираем только те биты, которые находятся по нашим индексам
        selected_bits = flat_extracted[indices].cpu().numpy()
        
        # 4. Перевод обратно в текст
        decoded_text = bits_to_text(selected_bits)

    print(f"Извлечено: {decoded_text}")

if __name__ == "__main__":
    # Укажите путь к картинке с секретом и путь к весам декодера
    STEGO_IMAGE_PATH = 'result_stego.png' # Замените на вашу картинку
    DECODER_WEIGHTS = 'steganogan_decoder.pth'
    
    extract_message(STEGO_IMAGE_PATH, DECODER_WEIGHTS, max_chars=20)