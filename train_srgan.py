import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader
from torchvision.models import vgg19, VGG19_Weights
import matplotlib.pyplot as plt

from dataset import ArchivalDataset
from model import Generator, Discriminator # Import Twoich modeli!

BATCH_SIZE = 16
NUM_EPOCHS = 200
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class VGGLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:36].eval().to(DEVICE)
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.mse = nn.MSELoss()

    def forward(self, generated, target):
        # Normalizacja z [-1, 1] do standardu ImageNet (konieczne dla VGG!)
        gen_norm = (generated + 1) / 2.0
        target_norm = (target + 1) / 2.0
        return self.mse(self.vgg(gen_norm), self.vgg(target_norm))

def main():
    print(f"Rozpoczynam Faze 2: Trening SRGAN na urządzeniu: {DEVICE}")
    
    loader = DataLoader(ArchivalDataset("dataset/train_HR"), batch_size=BATCH_SIZE, shuffle=True)
    
    generator = Generator().to(DEVICE)
    # Ładowanie wag z fazy 1 (Kluczowe!)
    generator.load_state_dict(torch.load("generator_pretrained.pth"))
    
    discriminator = Discriminator().to(DEVICE)
    vgg_loss = VGGLoss()
    bce_loss = nn.BCEWithLogitsLoss()
    
    opt_G = optim.Adam(generator.parameters(), lr=LR, betas=(0.9, 0.999))
    opt_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(0.9, 0.999))
    
    # Schedulery - zmniejszenie LR o połowę co 100 epok
    scheduler_G = StepLR(opt_G, step_size=100, gamma=0.5)
    scheduler_D = StepLR(opt_D, step_size=100, gamma=0.5)
    
    scaler = torch.amp.GradScaler('cuda')
    
    g_losses, d_losses = [], []
    
    for epoch in range(NUM_EPOCHS):
        generator.train()
        discriminator.train()
        avg_g_loss, avg_d_loss = 0, 0
        
        for lr, hr in loader:
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            
            # --- Trening Dyskryminatora ---
            opt_D.zero_grad()
            with torch.amp.autocast('cuda'):
                fake = generator(lr)
                d_real = discriminator(hr)
                d_fake = discriminator(fake.detach())
                
                loss_d_real = bce_loss(d_real, torch.ones_like(d_real))
                loss_d_fake = bce_loss(d_fake, torch.zeros_like(d_fake))
                loss_d = loss_d_real + loss_d_fake
                
            scaler.scale(loss_d).backward()
            scaler.step(opt_D)
            
            # --- Trening Generatora ---
            opt_G.zero_grad()
            with torch.amp.autocast('cuda'):
                d_fake_pred = discriminator(fake)
                loss_g_bce = bce_loss(d_fake_pred, torch.ones_like(d_fake_pred))
                loss_vgg = vgg_loss(fake, hr)
                
                # lambda = 1e-3 (zgodnie z Tabelą 3.2)
                loss_g = loss_vgg + (1e-3 * loss_g_bce) 
                
            scaler.scale(loss_g).backward()
            scaler.step(opt_G)
            scaler.update()
            
            avg_g_loss += loss_g.item()
            avg_d_loss += loss_d.item()
            
        scheduler_G.step()
        scheduler_D.step()
        
        # Zapisywanie danych do wykresu
        g_losses.append(avg_g_loss / len(loader))
        d_losses.append(avg_d_loss / len(loader))
        
        print(f"Epoka [{epoch+1}/{NUM_EPOCHS}] | G Loss: {g_losses[-1]:.4f} | D Loss: {d_losses[-1]:.4f}")
        
    # --- Generowanie wykresu do pracy magisterskiej (Rysunek 3.2) ---
    plt.figure(figsize=(10,5))
    plt.plot(g_losses, label='Strata Generatora (Percepcyjna + Przeciwnika)')
    plt.plot(d_losses, label='Strata Dyskryminatora (BCE)')
    plt.title('Rywalizacja w architekturze SRGAN (Faza GAN)')
    plt.xlabel('Epoka')
    plt.ylabel('Wartość funkcji straty')
    plt.legend()
    plt.grid(True)
    plt.savefig('rysunek_3_2_wykres_gan.png')
    
    torch.save(generator.state_dict(), "generator_final_srgan.pth")
    print("Trening zakończony! Wykres zapisano jako 'rysunek_3_2_wykres_gan.png'.")

if __name__ == "__main__":
    main()