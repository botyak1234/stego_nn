import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Импорт моделей
from models.encoder import BasicEncoder
from models.decoder import BasicDecoder
from models.discriminator import Discriminator

# Импорт метрик
from utils.metrics import calculate_psnr, calculate_ssim, calculate_ber
from utils.noise_layer import StegoNoise

from utils.dataset_loader import get_dataloader

# --- ГИПЕРПАРАМЕТРЫ ---
DATA_DEPTH = 1
EPOCHS = 20
BATCH_SIZE = 16
LR = 1e-4
IMAGE_SIZE = 128

# Веса лоссов
LAMBDA_RECON = 1.0  
LAMBDA_DECODE = 1.2 # Немного увеличим вес декодера, чтобы биты учились быстрее
LAMBDA_ADV = 0.01  

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Инициализация моделей и СЛОЯ ШУМА
    encoder = BasicEncoder(data_depth=DATA_DEPTH).to(device)
    decoder = BasicDecoder(data_depth=DATA_DEPTH).to(device)
    discriminator = Discriminator().to(device)
    
    noise_layer = StegoNoise(device)

    optimizer_enc_dec = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LR)
    optimizer_disc = optim.Adam(discriminator.parameters(), lr=LR)

    criterion_mse = nn.MSELoss()
    criterion_bce = nn.BCEWithLogitsLoss()

    # 2. Загрузка данных
    train_path = 'data/train' 
    if not os.path.exists(train_path):
        os.makedirs(train_path, exist_ok=True)
        print(f"Внимание: Положите изображения в {train_path}")

    dataloader = get_dataloader(train_path, batch_size=BATCH_SIZE, image_size=IMAGE_SIZE)

    print(f"Запуск на {device}. Поехали!")
    
    for epoch in range(EPOCHS):
        for cover_img, _ in dataloader:
            cover_img = cover_img.to(device)
            batch_curr_size = cover_img.size(0)
            secret_data = torch.randint(0, 2, (batch_curr_size, DATA_DEPTH, IMAGE_SIZE, IMAGE_SIZE)).float().to(device)

            # --- ШАГ 1: ТРЕНИРУЕМ ДИСКРИМИНАТОР ---
            optimizer_disc.zero_grad()
            stego_img = encoder(cover_img, secret_data)
            
            d_real = discriminator(cover_img)
            d_fake = discriminator(stego_img.detach())
            
            loss_d = criterion_bce(d_real, torch.ones_like(d_real)) + \
                     criterion_bce(d_fake, torch.zeros_like(d_fake))
            loss_d.backward()
            optimizer_disc.step()

            # --- ШАГ 2: ТРЕНИРУЕМ ЭНКОДЕР + ДЕКОДЕР ---
            optimizer_enc_dec.zero_grad()
            
            # 1. Прогоняем стего через ШУМ (для устойчивости)
            noised_stego = noise_layer(stego_img)
            
            # 2. Пытаемся декодировать из ШУМНОЙ картинки
            decoded_data = decoder(noised_stego)
            
            # 3. Проверяем реакцию дискриминатора на ЧИСТОЕ стего
            d_fake_adv = discriminator(stego_img)
            
            loss_adv = criterion_bce(d_fake_adv, torch.ones_like(d_fake_adv))
            loss_recon = criterion_mse(stego_img, cover_img)
            loss_decode = criterion_bce(decoded_data, secret_data)
            
            # Общий лосс
            loss_g = (LAMBDA_RECON * loss_recon) + \
                     (LAMBDA_DECODE * loss_decode) + \
                     (LAMBDA_ADV * loss_adv)
            
            loss_g.backward()
            optimizer_enc_dec.step()

        # Вывод метрик (упростил для краткости)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss G: {loss_g.item():.4f} | BER: {calculate_ber(secret_data, decoded_data):.4f}")

        # Сохранение весов
        torch.save(encoder.state_dict(), 'steganogan_encoder.pth')
        torch.save(decoder.state_dict(), 'steganogan_decoder.pth')

if __name__ == '__main__':
    main()