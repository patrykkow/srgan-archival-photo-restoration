import os
import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image
from model import Generator

# --- KONFIGURACJA ---
# Skrypt sam znajdzie pierwsze zdjęcie w folderze testowym
TEST_DIR = "dataset/test_HR"
PRETRAIN_WEIGHTS = "saved_models/generator_pretrain_final.pth"
GAN_WEIGHTS = "saved_models/generator_epoch_100.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(weights_path):
    model = Generator().to(DEVICE)
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE, weights_only=True))
    model.eval()
    return model

def main():
    print("Ładowanie modeli...")
    model_pretrain = load_model(PRETRAIN_WEIGHTS)
    model_gan = load_model(GAN_WEIGHTS)

    # Pobierz pierwsze zdjęcie z brzegu
    img_name = os.listdir(TEST_DIR)[0]
    img_path = os.path.join(TEST_DIR, img_name)
    
    # Ładowanie i transformacje
    img_pil = Image.open(img_path).convert("RGB")
    
    # Tworzymy zepsuty obrazek (LR)
    lr_transform = transforms.Compose([
        transforms.Resize((img_pil.height // 4, img_pil.width // 4), interpolation=Image.BICUBIC),
    ])
    img_lr_pil = lr_transform(img_pil)
    
    # Przygotowanie tensorów dla modeli
    tensor_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    img_lr_tensor = tensor_transform(img_lr_pil).unsqueeze(0).to(DEVICE)

    print("Generowanie obrazów...")
    with torch.no_grad():
        # Bicubic (Zwykłe powiększenie w Photoshopie)
        img_bicubic = img_lr_pil.resize((img_pil.width, img_pil.height), Image.BICUBIC)
        
        # Odtwarzanie modelami AI
        out_pretrain = model_pretrain(img_lr_tensor)
        out_gan = model_gan(img_lr_tensor)

    # Funkcja pomocnicza do zamiany tensora na obrazek wyświetlany
    def to_img(tensor):
        tensor = tensor.squeeze(0).cpu()
        tensor = tensor * 0.5 + 0.5 # Cofnięcie normalizacji
        return transforms.ToPILImage()(tensor)

    # Budujemy wykres
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    axes[0].imshow(img_pil)
    axes[0].set_title("Oryginał (HR)")
    axes[0].axis('off')
    
    axes[1].imshow(img_bicubic)
    axes[1].set_title("Algorytm Bicubic")
    axes[1].axis('off')
    
    axes[2].imshow(to_img(out_pretrain))
    axes[2].set_title("SRResNet (Rozgrzewka MSE)")
    axes[2].axis('off')
    
    axes[3].imshow(to_img(out_gan))
    axes[3].set_title("Pełny SRGAN (100 Epok)")
    axes[3].axis('off')

    plt.tight_layout()
    plt.savefig("porownanie_wynikow.png", dpi=300)
    print("SUKCES! Zapisano plik 'porownanie_wynikow.png' w folderze projektu.")
    plt.show()

if __name__ == "__main__":
    main()