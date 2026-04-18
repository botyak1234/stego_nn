import torch
import torch.nn as nn
import torch.optim as optim
import random
import string
from torchvision import models

from models.encoder import ImprovedEncoder
from models.decoder import ImprovedDecoder
from models.discriminator import ImprovedDiscriminator

from utils.dataset_loader import get_dataloader
from utils.metrics import calculate_psnr, calculate_ber
from utils.noise_layer import StegoNoise


# =====================================================
# CONFIG
# =====================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 30
BATCH_SIZE = 16
IMAGE_SIZE = 128
DATA_DEPTH = 3
LR = 1e-4

LAMBDA_RECON = 5
LAMBDA_PERC = 1
LAMBDA_DECODE = 5
LAMBDA_ADV = 0.5

TOTAL_SIZE = DATA_DEPTH * IMAGE_SIZE * IMAGE_SIZE
MAX_BITS = 4096

INDICES = torch.linspace(0, TOTAL_SIZE - 1, steps=MAX_BITS).long().to(DEVICE)


# =====================================================
# TEXT
# =====================================================
def random_text(max_len=50):
    length = random.randint(10, max_len)
    return ''.join(random.choices(string.ascii_letters + string.digits, k=length))


def text_to_bits(text):
    return [int(b) for char in text for b in bin(ord(char))[2:].zfill(8)]


def encode_bits(bits):
    return [b for bit in bits for b in (bit, bit, bit)]  # ECC


# =====================================================
# 🔥 FIXED SECRET GENERATION
# =====================================================
def build_secret_tensor(batch_size):
    texts = [random_text() for _ in range(batch_size)]
    bits_list = [encode_bits(text_to_bits(t)) for t in texts]

    # 🔥 баланс 0/1
    secret_small = torch.randint(0, 2, (batch_size, MAX_BITS),
                                 dtype=torch.float32, device=DEVICE)

    for i, bits in enumerate(bits_list):
        n = min(len(bits), MAX_BITS)
        secret_small[i, :n] = torch.tensor(bits[:n], device=DEVICE)

    secret_full = torch.zeros((batch_size, TOTAL_SIZE), device=DEVICE)
    secret_full[:, INDICES] = secret_small

    return secret_full.view(batch_size, DATA_DEPTH, IMAGE_SIZE, IMAGE_SIZE)


# =====================================================
# MAIN
# =====================================================
def main():

    train_loader = get_dataloader(
        "data/train",
        batch_size=BATCH_SIZE,
        image_size=IMAGE_SIZE,
        shuffle=True
    )

    encoder = ImprovedEncoder(DATA_DEPTH).to(DEVICE)
    decoder = ImprovedDecoder(DATA_DEPTH).to(DEVICE)
    discriminator = ImprovedDiscriminator().to(DEVICE)

    noise_layer = StegoNoise(DEVICE)

    opt_enc_dec = optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()), lr=LR
    )
    opt_disc = optim.Adam(discriminator.parameters(), lr=LR)

    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    mse = nn.MSELoss()

    # VGG
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features[:16]
    vgg = vgg.to(DEVICE).eval()
    for p in vgg.parameters():
        p.requires_grad = False

    def perceptual(x, y):
        return mse(vgg(x), vgg(y))

    print(f"🚀 Training on {DEVICE}")

    for epoch in range(EPOCHS):
        for batch_idx, (cover, _) in enumerate(train_loader):

            cover = cover.to(DEVICE)
            batch_size = cover.size(0)

            secret = build_secret_tensor(batch_size)

            # =====================
            # DISCRIMINATOR
            # =====================
            opt_disc.zero_grad()

            with torch.no_grad():
                stego = encoder(cover, secret)

            d_real = discriminator(cover)
            d_fake = discriminator(stego.detach())

            loss_d = (
                bce(d_real, torch.ones_like(d_real)) +
                bce(d_fake, torch.zeros_like(d_fake))
            )

            loss_d.backward()
            opt_disc.step()

            # =====================
            # GENERATOR
            # =====================
            opt_enc_dec.zero_grad()

            stego = encoder(cover, secret)
            noised = noise_layer(stego)

            decoded = decoder(noised)
            d_fake = discriminator(stego)

            # --- losses ---
            loss_recon = l1(stego, cover) + mse(stego, cover)
            loss_perc = perceptual(stego, cover)

            # 🔥 КЛЮЧЕВОЙ ФИКС
            flat_decoded = decoded.view(batch_size, -1)
            flat_secret = secret.view(batch_size, -1)

            selected_decoded = flat_decoded[:, INDICES]
            selected_secret = flat_secret[:, INDICES]

            loss_decode = bce(selected_decoded, selected_secret)

            loss_adv = bce(d_fake, torch.ones_like(d_fake))

            loss_g = (
                LAMBDA_RECON * loss_recon +
                LAMBDA_PERC * loss_perc +
                LAMBDA_DECODE * loss_decode +
                LAMBDA_ADV * loss_adv
            )

            loss_g.backward()
            opt_enc_dec.step()

            # =====================
            # LOG
            # =====================
            if batch_idx % 50 == 0:
                psnr = calculate_psnr(cover, stego)
                ber = calculate_ber(selected_secret, selected_decoded)

                print(
                    f"[Epoch {epoch+1}/{EPOCHS}] "
                    f"[Batch {batch_idx}] "
                    f"D: {loss_d.item():.3f} | "
                    f"G: {loss_g.item():.3f} | "
                    f"PSNR: {psnr:.2f} | "
                    f"REAL BER: {ber:.4f}"
                )

        torch.save(encoder.state_dict(), "steganogan_encoder.pth")
        torch.save(decoder.state_dict(), "steganogan_decoder.pth")

        print(f"✅ Epoch {epoch+1} completed")

    print("🔥 Training finished!")


# 🔥 WINDOWS FIX
if __name__ == "__main__":
    main()