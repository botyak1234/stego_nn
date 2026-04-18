import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from models.encoder import BasicEncoder
from models.decoder import BasicDecoder
from utils.embed import prepare_data_tensor, bits_to_text

def run_demo(cover_image_path, secret_text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = 128
    depth = 1

    print(f"--- Запуск демонстрации на {device} ---")
    
    # 1. Загрузка обученных моделей
    encoder = BasicEncoder(data_depth=depth).to(device)
    decoder = BasicDecoder(data_depth=depth).to(device)
    
    encoder.load_state_dict(torch.load('steganogan_encoder.pth', map_location=device))
    decoder.load_state_dict(torch.load('steganogan_decoder.pth', map_location=device))
    
    encoder.eval()
    decoder.eval()

    # 2. Подготовка изображения
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    
    cover_img = Image.open(cover_image_path).convert('RGB')
    cover_tensor = transform(cover_img).unsqueeze(0).to(device)

    # 3. Подготовка текста
    print(f"Прячем текст: '{secret_text}'")
    data_tensor, bits_count = prepare_data_tensor(secret_text, img_size, depth)
    data_tensor = data_tensor.to(device)

    # 4. ВНЕДРЕНИЕ (Энкодер)
    with torch.no_grad():
        stego_tensor = encoder(cover_tensor, data_tensor)
        
    # Сохраняем результат
    stego_path = 'demo_stego_result.png'
    save_image(stego_tensor, stego_path)
    print(f"Стего-изображение сохранено как: {stego_path}")

    # ==========================================
    # 5. ИЗВЛЕЧЕНИЕ (Декодер)
    # Загружаем сохраненную картинку заново (имитация передачи файла)
    # ==========================================
    received_img = Image.open(stego_path).convert('RGB')
    received_tensor = transform(received_img).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_output = decoder(received_tensor)
        # Сигмоида превращает логиты в вероятности (0..1)
        extracted_probs = torch.sigmoid(raw_output) 
        
        flat_extracted = extracted_probs.view(-1).cpu().numpy()
        
        # Берем только первые биты (одну копию текста)
        decoded_text = bits_to_text(flat_extracted[:bits_count])

    print("\n--- Результат извлечения ---")
    print(f"Извлеченный текст: '{decoded_text}'")
    
    # Считаем точность посимвольно (просто для красоты в консоли)
    matches = sum(1 for a, b in zip(secret_text, decoded_text) if a == b)
    accuracy = (matches / len(secret_text)) * 100 if len(secret_text) > 0 else 0
    print(f"Точность совпадения текста: {accuracy:.1f}%")

if __name__ == "__main__":
    # Положи любую картинку в корень проекта и назови ее test.jpg
    run_demo('test.jpg', 'Secret.')