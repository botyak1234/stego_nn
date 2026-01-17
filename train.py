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
    
    # 1. Инициализация
    encoder = BasicEncoder(data_depth=DATA_DEPTH).to(device)
    decoder = BasicDecoder(data_depth=DATA_DEPTH).to(device)
    discriminator = Discriminator().to(device)

    optimizer_enc_dec = optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=LR)
    optimizer_disc = optim.Adam(discriminator.parameters(), lr=LR)

    criterion_mse = nn.MSELoss()
    criterion_bce = nn.BCEWithLogitsLoss()

    # 2. Данные (пока FakeData, заменишь на свой лоадер)
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(), 
    ])
    dataset = datasets.FakeData(size=200, image_size=(3, IMAGE_SIZE, IMAGE_SIZE), transform=transform)
    train_path = 'data/train' 
    if not os.path.exists(train_path):
        os.makedirs(train_path)
        print(f"Внимание: Положите изображения в папку {train_path}")

    dataloader = get_dataloader(
        root_dir=train_path,
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE
    )

    print("Начинаем обучение...")
    
    for epoch in range(EPOCHS):
        # Словари для накопления метрик за эпоху
        epoch_stats = {
            'g_loss': 0.0, 'd_loss': 0.0, 
            'psnr': 0.0, 'ssim': 0.0, 'ber': 0.0
        }
        
        encoder.train()
        decoder.train()
        discriminator.train()

        for cover_img, _ in dataloader:
            cover_img = cover_img.to(device)
            batch_curr_size = cover_img.size(0)
            
            # Генерируем секретные биты
            secret_data = torch.randint(0, 2, (batch_curr_size, DATA_DEPTH, IMAGE_SIZE, IMAGE_SIZE)).float().to(device)

            # --- Шаг 1: Дискриминатор ---
            optimizer_disc.zero_grad()
            stego_img = encoder(cover_img, secret_data)
            
            d_real = discriminator(cover_img)
            d_fake = discriminator(stego_img.detach())
            
            loss_d = criterion_bce(d_real, torch.ones_like(d_real)) + \
                     criterion_bce(d_fake, torch.zeros_like(d_fake))
            
            loss_d.backward()
            optimizer_disc.step()

            # --- Шаг 2: Энкодер + Декодер ---
            optimizer_enc_dec.zero_grad()
            
            d_fake_adv = discriminator(stego_img)
            decoded_data = decoder(stego_img)
            
            loss_adv = criterion_bce(d_fake_adv, torch.ones_like(d_fake_adv))
            loss_recon = criterion_mse(stego_img, cover_img)
            loss_decode = criterion_bce(decoded_data, secret_data)
            
            loss_g = (LAMBDA_RECON * loss_recon) + \
                     (LAMBDA_DECODE * loss_decode) + \
                     (LAMBDA_ADV * loss_adv)
            
            loss_g.backward()
            optimizer_enc_dec.step()

            # --- Шаг 3: Расчет метрик (без градиентов) ---
            with torch.no_grad():
                epoch_stats['g_loss'] += loss_g.item()
                epoch_stats['d_loss'] += loss_d.item()
                epoch_stats['psnr'] += calculate_psnr(cover_img, stego_img)
                epoch_stats['ssim'] += calculate_ssim(cover_img, stego_img)
                epoch_stats['ber'] += calculate_ber(secret_data, decoded_data)

        # Вывод средних значений за эпоху
        num_batches = len(dataloader)
        print(f"Эпоха [{epoch+1}/{EPOCHS}]")
        print(f"  Loss: G={epoch_stats['g_loss']/num_batches:.4f}, D={epoch_stats['d_loss']/num_batches:.4f}")
        print(f"  Качество: PSNR={epoch_stats['psnr']/num_batches:.2f} dB, SSIM={epoch_stats['ssim']/num_batches:.4f}")
        print(f"  Ошибки: BER={epoch_stats['ber']/num_batches:.4f} (цель 0.0000)")
        print("-" * 30)

    # Сохранение весов
    torch.save(encoder.state_dict(), 'steganogan_encoder.pth')
    print("Модель сохранена!")

if __name__ == '__main__':
    main()