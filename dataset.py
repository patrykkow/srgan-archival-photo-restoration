import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import random

class ArchivalDataset(Dataset):
    def __init__(self, hr_dir, hr_size=384, lr_size=96):
        super().__init__()
        self.hr_dir = hr_dir
        self.image_filenames = [os.path.join(hr_dir, x) for x in os.listdir(hr_dir) if x.endswith(('.png', '.jpg', '.jpeg'))]
        
        # Transformacja dla obrazu wysokiej rozdzielczości (HR)
        self.hr_transform = transforms.Compose([
            transforms.RandomCrop(hr_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalizacja do [-1, 1]
        ])
        
        # Transformacja psująca obraz do niskiej rozdzielczości (LR) - symulacja archiwum
        self.lr_transform = transforms.Compose([
            transforms.Resize(lr_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)), # Rozmycie soczewki/skanera
        ])

    def __getitem__(self, index):
        img = Image.open(self.image_filenames[index]).convert('RGB')
        
        hr_image = self.hr_transform(img)
        
        # Tworzenie zepsutego obrazu LR
        lr_image = self.lr_transform(hr_image)
        
        # Dodawanie cyfrowego szumu (ziarno filmu)
        noise = torch.randn_like(lr_image) * 0.05
        lr_image = lr_image + noise
        lr_image = torch.clamp(lr_image, -1.0, 1.0) # Trzymamy wartości w ryzach
        
        return lr_image, hr_image

    def __len__(self):
        return len(self.image_filenames)
    

    