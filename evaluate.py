import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm
from model import Generator
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import gc

# --- KONFIGURACJA ---
TEST_DIR = "dataset/test_HR"
MODEL_WEIGHTS = "saved_models/generator_epoch_100.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Rozpoczynam ewaluację.")
    print(f"Model działa na: {DEVICE}, ale metryki liczymy na: CPU (ochrona przed OOM)")
    
    # Metryki wymuszone na CPU (.to("cpu"))
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to("cpu")
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to("cpu")
    lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type='vgg', normalize=True).to("cpu")

    # Ładowanie modelu SRGAN na GPU
    generator = Generator().to(DEVICE)
    generator.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    generator.eval()

    image_files = [f for f in os.listdir(TEST_DIR) if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    results_bicubic = {'psnr': 0, 'ssim': 0, 'lpips': 0}
    results_srgan = {'psnr': 0, 'ssim': 0, 'lpips': 0}

    with torch.no_grad():
        for img_name in tqdm(image_files, desc="Ocenianie obrazów"):
            img_path = os.path.join(TEST_DIR, img_name)
            img_pil = Image.open(img_path).convert('RGB')
            
            w, h = img_pil.size
            w, h = w - (w % 4), h - (h % 4)
            img_pil = img_pil.crop((0, 0, w, h))

            # Ground Truth (Oryginał HR) na GPU
            hr_tensor = transforms.ToTensor()(img_pil).unsqueeze(0).to(DEVICE)
            
            # Tworzenie zepsutego obrazu LR 
            lr_pil = img_pil.resize((w // 4, h // 4), Image.BICUBIC)
            lr_tensor = transforms.ToTensor()(lr_pil).unsqueeze(0).to(DEVICE)
            
            # Klasyczna interpolacja Bicubic
            bicubic_pil = lr_pil.resize((w, h), Image.BICUBIC)
            bicubic_tensor = transforms.ToTensor()(bicubic_pil).unsqueeze(0).to(DEVICE)
            
            # Rekonstrukcja SRGAN
            lr_tensor_gan = (lr_tensor * 2.0) - 1.0 
            srgan_tensor = generator(lr_tensor_gan)
            srgan_tensor = (srgan_tensor + 1.0) / 2.0 
            srgan_tensor = torch.clamp(srgan_tensor, 0.0, 1.0)

            # rzerzucamy wygenerowane obrazy na procesor (CPU)
            hr_cpu = hr_tensor.cpu()
            bicubic_cpu = bicubic_tensor.cpu()
            srgan_cpu = srgan_tensor.cpu()

            # --- OBLICZANIE METRYK (Bicubic vs HR) na CPU ---
            results_bicubic['psnr'] += psnr_metric(bicubic_cpu, hr_cpu).item()
            results_bicubic['ssim'] += ssim_metric(bicubic_cpu, hr_cpu).item()
            results_bicubic['lpips'] += lpips_metric(bicubic_cpu, hr_cpu).item()

            # --- OBLICZANIE METRYK (SRGAN vs HR) na CPU ---
            results_srgan['psnr'] += psnr_metric(srgan_cpu, hr_cpu).item()
            results_srgan['ssim'] += ssim_metric(srgan_cpu, hr_cpu).item()
            results_srgan['lpips'] += lpips_metric(srgan_cpu, hr_cpu).item()

            # Agresywne czyszczenie pamięci po każdym zdjęciu
            del hr_tensor, lr_tensor, bicubic_tensor, srgan_tensor, hr_cpu, bicubic_cpu, srgan_cpu
            gc.collect()
            torch.cuda.empty_cache()

    # --- UŚREDNIANIE I WYŚWIETLANIE WYNIKÓW ---
    num_imgs = len(image_files)
    for key in results_bicubic:
        results_bicubic[key] /= num_imgs
        results_srgan[key] /= num_imgs

    print("\n" + "="*50)
    print("GOTOWE WYNIKI DO TABELI W PRACY MAGISTERSKIEJ:")
    print("="*50)
    print(f"Metoda     | PSNR (wyżej=lepiej) | SSIM (wyżej=lepiej) | LPIPS (NIŻEJ=lepiej)")
    print("-" * 75)
    print(f"Bicubic    | {results_bicubic['psnr']:.2f} dB             | {results_bicubic['ssim']:.4f}              | {results_bicubic['lpips']:.4f}")
    print(f"SRGAN      | {results_srgan['psnr']:.2f} dB             | {results_srgan['ssim']:.4f}              | {results_srgan['lpips']:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()