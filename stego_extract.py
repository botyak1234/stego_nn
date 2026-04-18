import torch
from torchvision import transforms
from PIL import Image
from models.decoder import BasicDecoder
from utils.embed import bits_to_text

def extract_only(img_path, max_chars=5):
    device = torch.device("cpu")
    
    decoder = BasicDecoder(data_depth=1).to(device)
    decoder.load_state_dict(torch.load('steganogan_decoder.pth', map_location=device))
    decoder.eval()

    img = Image.open(img_path).convert('RGB')
    transform = transforms.ToTensor()
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        raw_output = decoder(img_tensor)
        extracted_probs = torch.sigmoid(raw_output)
        
        # Мы НЕ используем усреднение, чтобы проверить "чистую" работу
        flat_bits = (extracted_probs.view(-1) > 0.5).int().cpu().numpy()
        
        decoded_text = bits_to_text(flat_bits[:max_chars * 8])
        print(f"Попытка извлечения из {img_path}...")
        print(f"Результат: '{decoded_text}'")

if __name__ == "__main__":
    # Сюда можно подставить любой файл! 
    # Например, результат другого метода или просто левую картинку.
    extract_only('watermarked_image_lsb.png', max_chars=8)