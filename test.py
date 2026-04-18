import os
import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

from models.encoder import ImprovedEncoder
from models.decoder import ImprovedDecoder


# =====================================================
# CONFIG
# =====================================================
IMAGE_SIZE = 128
DATA_DEPTH = 3
MAX_BITS = 4096

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TOTAL_SIZE = DATA_DEPTH * IMAGE_SIZE * IMAGE_SIZE
INDICES = torch.linspace(0, TOTAL_SIZE - 1, steps=MAX_BITS).long()


# =====================================================
# TEXT
# =====================================================
def text_to_bits(text):
    bits = []
    for char in text:
        bits.extend([int(b) for b in bin(ord(char))[2:].zfill(8)])
    
    bits.extend([0]*8)  
    return bits


def encode_bits(bits):
    return [b for bit in bits for b in (bit, bit, bit)]


def decode_bits(bits):
    decoded = []
    for i in range(0, len(bits), 3):
        chunk = bits[i:i+3]
        if len(chunk) < 3:
            break
        decoded.append(1 if sum(chunk) >= 2 else 0)
    return decoded


# =====================================================
# SECRET (синхрон с train)
# =====================================================
def build_secret_tensor_from_bits(bits):
    secret_small = torch.randint(0, 2, (MAX_BITS,), dtype=torch.float32)

    n = min(len(bits), MAX_BITS)
    secret_small[:n] = torch.tensor(bits[:n], dtype=torch.float32)

    secret_full = torch.zeros(TOTAL_SIZE)
    secret_full[INDICES] = secret_small

    return secret_full.view(1, DATA_DEPTH, IMAGE_SIZE, IMAGE_SIZE)


# =====================================================
# DECODE
# =====================================================
def tensor_to_text(tensor):
    probs = torch.sigmoid(tensor)

    flat = probs.view(-1)
    selected = flat[INDICES.to(flat.device)]

    raw_bits = (selected > 0.5).int().cpu().numpy()
    bits = decode_bits(raw_bits)

    chars = []
    for i in range(0, len(bits), 8):
        byte = bits[i:i+8]
        if len(byte) < 8:
            break

        char_code = int("".join(map(str, byte)), 2)

        if char_code == 0:
            break

        if 32 <= char_code <= 126 or 1040 <= char_code <= 1103:
            chars.append(chr(char_code))
        else:
            chars.append('?')

    return "".join(chars)


# =====================================================
# TEST
# =====================================================
def run_test(image_path, secret_text):
    print(f"🧪 Тестирование на {DEVICE}...")

    encoder = ImprovedEncoder(DATA_DEPTH).to(DEVICE)
    decoder = ImprovedDecoder(DATA_DEPTH).to(DEVICE)

    encoder.load_state_dict(torch.load('steganogan_encoder.pth', map_location=DEVICE))
    decoder.load_state_dict(torch.load('steganogan_decoder.pth', map_location=DEVICE))

    encoder.eval()
    decoder.eval()

    img = Image.open(image_path).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE))
    cover = transforms.ToTensor()(img).unsqueeze(0).to(DEVICE)

    bits = encode_bits(text_to_bits(secret_text))
    secret = build_secret_tensor_from_bits(bits).to(DEVICE)

    with torch.no_grad():
        stego = encoder(cover, secret)

        decoded_mem = decoder(stego)
        print(f"\n🧠 Из памяти: '{tensor_to_text(decoded_mem)}'")

        stego_np = (stego.squeeze().cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        Image.fromarray(stego_np).save("stego_result.png")

        loaded = transforms.ToTensor()(Image.open("stego_result.png")).unsqueeze(0).to(DEVICE)
        decoded_file = decoder(loaded)

        print(f"💾 Из файла:  '{tensor_to_text(decoded_file)}'\n")
# =====================================================
    # VISUALIZATION
    # =====================================================

    cover_np = cover.squeeze().cpu().numpy().transpose(1, 2, 0)
    stego_np = stego.squeeze().cpu().numpy().transpose(1, 2, 0)

    # 🔥 Разница (усиливаем для наглядности)
    diff = np.abs(stego_np - cover_np)

    # разные масштабы для анализа
    diff_x5 = np.clip(diff * 5, 0, 1)
    diff_x10 = np.clip(diff * 10, 0, 1)
    diff_x20 = np.clip(diff * 20, 0, 1)

    plt.figure(figsize=(16, 8))

    # --- ORIGINAL ---
    plt.subplot(2, 3, 1)
    plt.title("Original")
    plt.imshow(cover_np)
    plt.axis('off')

    # --- STEGO ---
    plt.subplot(2, 3, 2)
    plt.title("Stego")
    plt.imshow(stego_np)
    plt.axis('off')

    # --- RAW DIFF ---
    plt.subplot(2, 3, 3)
    plt.title("Diff (raw)")
    plt.imshow(diff)
    plt.axis('off')

    # --- DIFF x5 ---
    plt.subplot(2, 3, 4)
    plt.title("Diff x5")
    plt.imshow(diff_x5)
    plt.axis('off')

    # --- DIFF x10 ---
    plt.subplot(2, 3, 5)
    plt.title("Diff x10")
    plt.imshow(diff_x10)
    plt.axis('off')

    # --- DIFF x20 ---
    plt.subplot(2, 3, 6)
    plt.title("Diff x20")
    plt.imshow(diff_x20)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("comparison.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    run_test("test.jpg", "kotik")