# SRGAN for archival photo restoration

PyTorch implementation of **SRGAN** ([Ledig et al., 2017](https://arxiv.org/abs/1609.04802)) for 4× single-image super-resolution, written for my master's thesis *Detail reconstruction in archival digital photographs using SRGAN networks* (Polish: *Rekonstrukcja detali w archiwalnych fotografiach cyfrowych z wykorzystaniem sieci typu SRGAN*, MSc in Artificial Intelligence and Machine Learning, WSB Merito University Wrocław, 2026).

Enlarging an old, low-resolution photo with classic interpolation only spreads the existing pixels, so fine detail such as fur, fabric or film grain comes out blurred. This project trains a generator to synthesise that detail instead, and compares it with bicubic interpolation and an MSE-trained baseline.

![4x upscaling of a squirrel's eye: bicubic, SRResNet, SRGAN and the original](docs/comparison.png)

<sub>4× upscaling of a test image: a 128 × 128 px crop enlarged 3× with nearest-neighbour. Bicubic and SRResNet stay smooth; SRGAN adds grain-like texture, along with some colour noise.</sub>

## Results

Averages reported in the thesis (Table 4.1) for 4× upscaling. Higher PSNR and SSIM are better; lower LPIPS is better.

| Method | PSNR [dB] ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Bicubic interpolation | 25.81 | 0.6961 | **0.3266** |
| SRResNet (phase 1, MSE loss only) | **26.09** | **0.7012** | 0.3812 |
| SRGAN (phase 2, full model) | 21.81 | 0.5658 | 0.3636 |

The GAN scores lowest on PSNR and SSIM, which is the expected trade-off rather than a bug. Both metrics reward pixel-exact, averaged predictions, which is what the MSE-trained SRResNet learns. The adversarial loss pushes the generator towards plausible high-frequency texture that cannot match the original pixel for pixel (the perception–distortion trade-off, [Blau & Michaeli, 2018](https://arxiv.org/abs/1711.06077)). On LPIPS the GAN improves on SRResNet but not on bicubic interpolation.

Evaluation protocol (`evaluate.py`): every test image is downscaled 4× with bicubic interpolation, upscaled back by each method and compared with the original.

## How it works

```mermaid
flowchart LR
    IN["LR input"] --> C1["Conv 9×9 · 64<br/>PReLU"]
    C1 --> RB["16 × residual block<br/>Conv–BN–PReLU–Conv–BN"]
    RB --> C2["Conv 3×3 · 64<br/>BN"]
    C2 --> ADD(("+"))
    C1 -. global skip .-> ADD
    ADD --> UP["2 × upsampling block<br/>Conv 3×3 · 256 → PixelShuffle ×2 → PReLU"]
    UP --> C3["Conv 9×9 · 3<br/>tanh"]
    C3 --> OUT["SR output, 4× larger"]
```

- **Generator** – the SRResNet above, about 1.55 M parameters.
- **Discriminator** – 8 convolutional blocks (64 → 512 filters, LeakyReLU 0.2, BatchNorm except in the first block, stride 2 in every second block), then global average pooling and 1×1 convolutions in place of dense layers. It outputs a logit for `BCEWithLogitsLoss`, which stays stable under mixed precision.
- **Loss** – MSE between VGG19 feature maps (up to `conv5_4`) of the generated and the real image, plus 10⁻³ × the adversarial loss.
- **Two-phase training** – the generator is first pre-trained with pixel MSE (SRResNet), and adversarial training starts from those weights.
- **Archival degradation model** – `ArchivalDataset` creates the low-resolution input on the fly: random 384 px crop → bicubic ↓4 → Gaussian blur (σ 0.1–2.0) for lens and scanner softness → Gaussian noise for film grain.

| Setting | Value |
|---|---|
| Training data | [DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/), 800 HR training images |
| Patches | 384 × 384 HR → 96 × 96 LR, random crop and horizontal flip |
| Batch size | 16 |
| Optimiser | Adam, lr 1e-4, β = (0.9, 0.999) |
| Phase 1 | 100 epochs, pixel MSE |
| Phase 2 | 100 epochs (`train.py`), or 200 epochs with the LR halved every 100 (`train_srgan.py`) |
| Precision | mixed (`torch.amp`) |
| Hardware | NVIDIA GeForce RTX 2060 6 GB, Intel Core i7-9700K, 16 GB RAM |

## Repository layout

| File | Purpose |
|---|---|
| `model.py` | Generator, Discriminator and VGG19 feature extractor |
| `dataset.py` | `ArchivalDataset`: HR crops plus the archival degradation model |
| `pretrain_srresnet.py` | Phase 1 on `ArchivalDataset` → `generator_pretrained.pth` |
| `train_srgan.py` | Phase 2 on `ArchivalDataset`, 200 epochs → `generator_final_srgan.pth` and a loss plot |
| `pretrain.py` | Phase 1 with bicubic-only degradation → `saved_models/generator_pretrain_final.pth` |
| `train.py` | Phase 2 with bicubic-only degradation, a checkpoint every 10 epochs → `saved_models/generator_epoch_N.pth` |
| `evaluate.py` | PSNR, SSIM and LPIPS of bicubic vs SRGAN over `dataset/test_HR` |
| `inference.py` | Side-by-side figure: original, bicubic, SRResNet and SRGAN |

The repository keeps both training variants. `pretrain_srresnet.py` + `train_srgan.py` use the archival degradation model. `pretrain.py` + `train.py` use plain bicubic downscaling, the same degradation that `evaluate.py` and `inference.py` apply, and load data in the main process (`num_workers=0`) for stability on Windows. The evaluation scripts and the released weights come from this second variant.

Code comments and console messages are in Polish.

## Getting started

```bash
git clone https://github.com/patrykkow/srgan-archival-photo-restoration.git
cd srgan-archival-photo-restoration
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Tested with Python 3.10 and PyTorch 2.5.1 (CUDA 11.8). The VGG backbones for the perceptual loss and LPIPS download automatically on first use.

**Data** – the scripts expect this layout (not included in the repository):

```
dataset/
├── train_HR/   # DIV2K "Train Data (HR images)": 0001.png … 0800.png
└── test_HR/    # your own high-resolution test images (.png / .jpg)
```

**Pretrained weights** – download `generator_pretrain_final.pth` (SRResNet) and `generator_epoch_100.pth` (SRGAN) from [Releases](https://github.com/patrykkow/srgan-archival-photo-restoration/releases) into `saved_models/`.

```bash
python inference.py    # figure for the first image in dataset/test_HR -> porownanie_wynikow.png
python evaluate.py     # average PSNR / SSIM / LPIPS over dataset/test_HR
```

**Training from scratch**

```bash
python pretrain.py     # phase 1: SRResNet, MSE loss
python train.py        # phase 2: SRGAN, starts from the phase 1 weights
```

## Limitations

- The model learns from clean DIV2K photos with synthetic degradation. Real archival damage such as scratches, silvering or fading is not modelled.
- GAN outputs still show colour noise and, at times, checkerboard artefacts. Training was limited by a single 6 GB GPU.
- The texture SRGAN adds is plausible, not recovered. That matters when a restored photo is treated as a historical record.

## References

- C. Ledig et al., *Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network*, CVPR 2017 ([arXiv:1609.04802](https://arxiv.org/abs/1609.04802))
- E. Agustsson, R. Timofte, *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*, CVPR Workshops 2017 ([DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/))
- R. Zhang et al., *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*, CVPR 2018 ([arXiv:1801.03924](https://arxiv.org/abs/1801.03924))
- Y. Blau, T. Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018 ([arXiv:1711.06077](https://arxiv.org/abs/1711.06077))

## Author

Patryk Kowalczyk, MSc in Artificial Intelligence and Machine Learning, WSB Merito University Wrocław.
[LinkedIn](https://www.linkedin.com/in/patryk-kowalczyk-it/) · [Behance](https://www.behance.net/patrykdesign) · [GitHub](https://github.com/patrykkow)
