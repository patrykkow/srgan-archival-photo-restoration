import torch
import torch.nn as nn
from torchvision.models import vgg19

# --- GENERATOR ---
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        res = self.conv1(x)
        res = self.bn1(res)
        res = self.prelu(res)
        res = self.conv2(res)
        res = self.bn2(res)
        return x + res # Połączenie skrótowe (skip connection)

class Generator(nn.Module):
    def __init__(self, scale_factor=4):
        super(Generator, self).__init__()
        
        # Warstwa wejściowa
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, stride=1, padding=4),
            nn.PReLU()
        )
        
        # 16 Bloków rezydualnych
        res_blocks = []
        for _ in range(16):
            res_blocks.append(ResidualBlock(64))
        self.res_blocks = nn.Sequential(*res_blocks)
        
        # Warstwa po blokach rezydualnych
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64)
        )
        
        # Bloki Upsampling (PixelShuffle)
        upsampling = []
        for _ in range(2): # 2 bloki dla powiększenia x4 (2x2)
            upsampling += [
                nn.Conv2d(64, 256, kernel_size=3, stride=1, padding=1),
                nn.PixelShuffle(upscale_factor=2),
                nn.PReLU()
            ]
        self.upsampling = nn.Sequential(*upsampling)
        
        # Warstwa wyjściowa
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=9, stride=1, padding=4),
            nn.Tanh() # Wynik w przedziale [-1, 1]
        )

    def forward(self, x):
        out1 = self.conv1(x)
        out = self.res_blocks(out1)
        out2 = self.conv2(out)
        out = out1 + out2 # Globalne połączenie skrótowe
        out = self.upsampling(out)
        out = self.conv3(out)
        return out

# --- DYSKRYMINATOR ---
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        
        def discriminator_block(in_filters, out_filters, stride, normalize):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=3, stride=stride, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(3, 64, stride=1, normalize=False),
            *discriminator_block(64, 64, stride=2, normalize=True),
            *discriminator_block(64, 128, stride=1, normalize=True),
            *discriminator_block(128, 128, stride=2, normalize=True),
            *discriminator_block(128, 256, stride=1, normalize=True),
            *discriminator_block(256, 256, stride=2, normalize=True),
            *discriminator_block(256, 512, stride=1, normalize=True),
            *discriminator_block(512, 512, stride=2, normalize=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 1024, kernel_size=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(1024, 1, kernel_size=1)
            # Uwaga: nn.Sigmoid() zostało stąd celowo usunięte dla poprawnego działania BCEWithLogitsLoss
        )

    def forward(self, img):
        return self.model(img).view(-1, 1)

# --- EKSTRAKTOR CECH VGG (do Perceptual Loss) ---
class FeatureExtractor(nn.Module):
    def __init__(self):
        super(FeatureExtractor, self).__init__()
        # Zaktualizowany parametr ładowania wag VGG, żeby nie sypało ostrzeżeniami
        vgg19_model = vgg19(weights='DEFAULT')
        # Pobieramy warstwy do 'features.35'
        self.feature_extractor = nn.Sequential(*list(vgg19_model.features.children())[:36])
        self.feature_extractor.eval()
        
        # Blokujemy trenowanie VGG, żeby oszczędzić RAM na karcie
        for param in self.feature_extractor.parameters():
            param.requires_grad = False

    def forward(self, img):
        return self.feature_extractor(img)