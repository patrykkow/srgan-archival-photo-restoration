import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import multiprocessing
from tqdm import tqdm

from model import Generator, Discriminator, FeatureExtractor

# --- KONFIGURACJA (Tu możesz zmieniać parametry) ---
BATCH_SIZE = 16       # Max dla RTX 2060 6GB
EPOCHS = 100
LR = 0.0001           # Learning rate
HR_SIZE = 384         # Rozmiar wycinka wysokiej rozdzielczości
DATASET_DIR = "dataset/train_HR" # Folder ze zdjęciami

# --- PRZYGOTOWANIE DANYCH ---
class ImageDataset(Dataset):
    def __init__(self, root_dir, hr_size=384):
        self.img_paths = [os.path.join(root_dir, x) for x in os.listdir(root_dir)]
        
        # Transformacja HR (Wycinanie kwadratu)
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
        # Tworzymy LR na podstawie wyciętego HR
        img_lr = transforms.Resize(384 // 4, interpolation=Image.BICUBIC)(transforms.ToPILImage()(img_hr * 0.5 + 0.5))
        img_lr = transforms.ToTensor()(img_lr)
        img_lr = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))(img_lr)
        return {"lr": img_lr, "hr": img_hr}

# ==========================================
# GŁÓWNA PĘTLA URUCHOMIENIOWA 
# ==========================================
if __name__ == '__main__':
    # Blokuje zawieszanie terminala w Windowsie
    multiprocessing.freeze_support() 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Używam urządzenia: {device}")

    # --- INICJALIZACJA ---
    dataset = ImageDataset(DATASET_DIR, hr_size=HR_SIZE)
    # BEZPIECZEŃSTWO WINDOWS: num_workers=0!
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    feature_extractor = FeatureExtractor().to(device)

    # ---> ŁADOWANIE WAG Z PRE-TRAININGU <---
    pretrain_path = "saved_models/generator_pretrain_final.pth"
    if os.path.exists(pretrain_path):
        generator.load_state_dict(torch.load(pretrain_path, map_location=device, weights_only=True))
        print("SUKCES: Załadowano wagi z pre-trainingu! Dyskryminator wkracza do gry.")
    else:
        print("UWAGA: Nie znaleziono pliku pre-trainingu. Model startuje od zera!")
    # ---------------------------------------

    # Zmiana na BCEWithLogitsLoss dla stabilności AMP
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_content = nn.MSELoss()

    optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.9, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.9, 0.999))

    # Automatic Mixed Precision (AMP) dla karty RTX
    scaler = torch.amp.GradScaler('cuda')
    os.makedirs("saved_models", exist_ok=True)

    # --- PĘTLA TRENINGOWA ---
    print("\nRozpoczynam główny trening SRGAN...")
    for epoch in range(EPOCHS):
        loop = tqdm(dataloader, leave=True)
        loop.set_description(f"Epoka [{epoch+1}/{EPOCHS}]")
        
        for i, imgs in enumerate(loop):
            imgs_lr = imgs["lr"].to(device)
            imgs_hr = imgs["hr"].to(device)
            
            valid = torch.ones((imgs_lr.size(0), 1), device=device, dtype=torch.float32)
            fake = torch.zeros((imgs_lr.size(0), 1), device=device, dtype=torch.float32)

            # ------------------
            # Trenowanie Generatora
            # ------------------
            optimizer_G.zero_grad()
            with torch.amp.autocast('cuda'):
                gen_hr = generator(imgs_lr)
                
                # Strata przeciwnika
                loss_GAN = criterion_GAN(discriminator(gen_hr), valid)
                
                # Strata percepcyjna (VGG)
                gen_features = feature_extractor(gen_hr)
                real_features = feature_extractor(imgs_hr)
                loss_content = criterion_content(gen_features, real_features)
                
                # Całkowita strata SRGAN
                loss_G = loss_content + 1e-3 * loss_GAN
                
            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)

            # ---------------------
            # Trenowanie Dyskryminatora
            # ---------------------
            optimizer_D.zero_grad()
            with torch.amp.autocast('cuda'):
                loss_real = criterion_GAN(discriminator(imgs_hr), valid)
                loss_fake = criterion_GAN(discriminator(gen_hr.detach()), fake)
                loss_D = (loss_real + loss_fake) / 2

            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)
            scaler.update()

            # Wyświetlanie postępu
            loop.set_postfix(loss_G=loss_G.item(), loss_D=loss_D.item())
            
        # Zapis wag co 10 epok
        if (epoch + 1) % 10 == 0:
            torch.save(generator.state_dict(), f"saved_models/generator_epoch_{epoch+1}.pth")
            print(f"\nZapisano model w epoce {epoch+1}")