import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class SteganoDataset(Dataset):
    def __init__(self, root_dir, image_size=128, transform=None):
        """
        root_dir: Путь к папке с картинками (например, 'data/train')
        image_size: Размер, к которому будут приводиться изображения
        """
        self.root_dir = root_dir
        self.image_names = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if transform:
            self.transform = transform
        else:
            # Стандартная обработка для стеганографии
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(), # Аугментация для устойчивости
                transforms.ToTensor(),             # Перевод в [0, 1]
            ])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_names[idx])
        image = Image.open(img_path).convert('RGB') # Важно: всегда в RGB
        
        if self.transform:
            image = self.transform(image)
            
        return image, 0 # Возвращаем 0 как фиктивную метку класса

def get_dataloader(root_dir, batch_size=16, image_size=128, shuffle=True):
    dataset = SteganoDataset(root_dir, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
    return loader