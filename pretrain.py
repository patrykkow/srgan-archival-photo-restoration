import os
# --- INŻYNIERSKA TARCZA DLA WINDOWSA ---
# Wymusza na systemie zignorowanie konfliktu bibliotek OpenMP, który zawiesza import PyTorcha
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import multiprocessing

# Importujemy TYLKO model
from model import Generator

# --- KONFIGURACJA ---
BATCH_SIZE = 16
HR_SIZE = 384
DATASET_DIR = "dataset/train_HR"

class ImageDataset(Dataset):
    def __init__(self, root_dir, hr_size=384):
        self.img_paths = [os.path.join(root_dir, x) for x in os.listdir(root_dir)]
        self.hr_transform = transforms.Compose([
            transforms.RandomCrop(hr_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, index):
        img = Image.open(self.img_paths[index]).convert("RGB")
        img_hr = self.hr_transform(img)
        img_lr = transforms.Resize(384 // 4, interpolation=Image.BICUBIC)(transforms.ToPILImage()(img_hr * 0.5 + 0.5))
        img_lr = transforms.ToTensor()(img_lr)
        img_lr = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(img_lr)
        return {"lr": img_lr, "hr": img_hr}


def pretrain():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Połączono z urządzeniem: {device}")
    
    dataset = ImageDataset(DATASET_DIR, hr_size=HR_SIZE)
    # Zabezpieczenie nr 2: num_workers=0 dla stabilności na Windowsie
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    generator = Generator().to(device)
    optimizer = optim.Adam(generator.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler('cuda')
    os.makedirs("saved_models", exist_ok=True)

    print("Uruchamiam główną pętlę uczącą (Faza MSE)...")
    for epoch in range(100):
        loop = tqdm(dataloader, leave=True)
        epoch_loss = 0
        
        for imgs in loop:
            imgs_lr = imgs["lr"].to(device)
            imgs_hr = imgs["hr"].to(device)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                gen_hr = generator(imgs_lr)
                loss = criterion(gen_hr, imgs_hr)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            loop.set_description(f"Epoka [{epoch+1}/100]")
            loop.set_postfix(mse_loss=loss.item())
        
        if (epoch + 1) == 100:
            torch.save(generator.state_dict(), "saved_models/generator_pretrain_final.pth")
            print("\nSUKCES! Zapisano wagi po pre-trainingu do pliku 'generator_pretrain_final.pth'.")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    pretrain()