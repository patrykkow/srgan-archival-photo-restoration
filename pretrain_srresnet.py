import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ArchivalDataset
from model import Generator 

BATCH_SIZE = 16
NUM_EPOCHS = 100
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Rozpoczynam Faze 1: Pre-training SRResNet na urządzeniu: {DEVICE}")
    
    dataset = ArchivalDataset(hr_dir="dataset/train_HR")
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    generator = Generator().to(DEVICE)
    optimizer = optim.Adam(generator.parameters(), lr=LR, betas=(0.9, 0.999))
    criterion = nn.MSELoss()
    scaler = torch.amp.GradScaler('cuda') 
    
    for epoch in range(NUM_EPOCHS):
        generator.train()
        epoch_loss = 0
        
        for lr_imgs, hr_imgs in loader:
            lr_imgs, hr_imgs = lr_imgs.to(DEVICE), hr_imgs.to(DEVICE)
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                fake_hr = generator(lr_imgs)
                loss = criterion(fake_hr, hr_imgs)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            
        print(f"Epoka [{epoch+1}/{NUM_EPOCHS}] | MSE Loss: {epoch_loss/len(loader):.4f}")
        
    torch.save(generator.state_dict(), "generator_pretrained.pth")
    print("Faza 1 zakończona. Zapisano wagi generatora do 'generator_pretrained.pth'.")

if __name__ == "__main__":
    main()


    