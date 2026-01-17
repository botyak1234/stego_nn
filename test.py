import torch
from torchvision import transforms
from PIL import Image
from models.encoder import BasicEncoder
from models.decoder import BasicDecoder
from utils.embed import prepare_data_tensor, bits_to_text
import matplotlib.pyplot as plt

def run_demo(img_path, secret_text):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = 128
    depth = 1

    # 1. Загрузка моделей
    encoder = BasicEncoder(data_depth=depth).to(device)
    decoder = BasicDecoder(data_depth=depth).to(device)
    
    # Загружаем обученные веса (после train.py)
    encoder.load_state_dict(torch.load('steganogan_encoder.pth', map_location=device))
    encoder.eval()
    decoder.eval()

    # 2. Подготовка картинки
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    cover_img = transform(Image.open(img_path).convert('RGB')).unsqueeze(0).to(device)

    # 3. Подготовка данных
    data_tensor, length = prepare_data_tensor(secret_text, img_size, depth)
    data_tensor = data_tensor.to(device)

    # 4. Стеганография (Прячем)
    with torch.no_grad():
        stego_img = encoder(cover_img, data_tensor)
        # Ограничиваем значения пикселей [0, 1]
        stego_img = torch.clamp(stego_img, 0, 1)

    # 5. Экстракция (Достаем)
    with torch.no_grad():
        extracted_data = decoder(stego_img)
        # Берем только те биты, что мы записали (по длине текста)
        flat_extracted = extracted_data.view(-1).cpu().numpy()
        decoded_text = bits_to_text(flat_extracted[:length])

    print(f"Оригинальный текст: {secret_text}")
    print(f"Извлеченный текст: {decoded_text}")

    # 6. Визуализация для диплома
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.title("Оригинал")
    plt.imshow(cover_img.squeeze().cpu().permute(1, 2, 0))
    
    plt.subplot(1, 3, 2)
    plt.title("Стего (с данными)")
    plt.imshow(stego_img.squeeze().cpu().permute(1, 2, 0))
    
    plt.subplot(1, 3, 3)
    plt.title("Разница (усиленная)")
    diff = torch.abs(cover_img - stego_img) * 10 # Усиливаем в 10 раз для видимости
    plt.imshow(diff.squeeze().cpu().permute(1, 2, 0))
    
    plt.savefig('result.png')
    plt.show()

if __name__ == "__main__":
    # Положи любую картинку test.jpg в корень или укажи путь
    run_demo('test.jpg', 'Diplom 2026')