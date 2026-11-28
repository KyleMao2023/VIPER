# VIPER: Token-level Privacy Leakage in Collaborative Vision Transformer Inference

**Official Playground Repository** for the paper:

> **Token-level Privacy Leakage: Transferable Model Inversion Against Vision Transformers in Collaborative Inference**  
> **Dunkai Mao, Dong Wang\*, Yizhi Ren**  
> School of Cyberspace, Hangzhou Dianzi University, Hangzhou, China  
> (\*Corresponding author)

---

## Overview

In collaborative (split) inference for AIoT, a cloud-hosted Vision Transformer (ViT) backbone streams intermediate token sequences to lightweight downstream modules. **VIPER** audits this exposure by showing that **instance-level model inversion against ViTs is inherently transferable**: an adversary with only a public pre-trained backbone and generic (or even purely synthetic) auxiliary data can reconstruct private inputs directly from intercepted tokens of a privately fine-tuned service—with **zero queries** and **zero access** to private weights, heads, or training data.

We study three strictly parameter-level black-box threat scenarios:

| Scenario | Adversary Knowledge & Setup | Core Research Question |
| :--- | :--- | :--- |
| **Scenario A (Reference Public Inversion)** | Public pre-trained ViT backbone $\mathbf{f}_0$ + generic public corpus $\mathcal{D}_{\text{pub}}$ (OpenImages) | What is the upper bound of token-level reconstructability when target and inverter share identical representations? |
| **Scenario B (Cross-Domain Auxiliary Shift)** | Public backbone $\mathbf{f}_0$ + disjoint/restricted auxiliary data (e.g., Cats vs. Dogs, CelebA, or **synthetic geometric primitives**) | Does the inverter learn the local geometric pseudo-inverse of $\mathbf{f}_0$ rather than memorizing natural-image priors? |
| **Scenario C (Zero-Query Private Service Transfer)** | Public inverter trained only on $\mathbf{f}_0$ applied passively to intercepted tokens $\mathbf{z}_\theta = \mathbf{f}_\theta(\mathbf{x})$ from a privately fine-tuned service | Does downstream adaptation (full fine-tuning, LoRA, DP-SGD, regularization, BiDO) neutralize passive token inversion? |

---

## Models & Datasets

| Category | Paper Full Setting | Playground Quickstart Option | Notes |
| :--- | :--- | :--- | :--- |
| **ViT Backbone** | `google/vit-large-patch16-224` (24L, 16H, $D=1024$) | `google/vit-base-patch16-224` (12L, 12H, $D=768$) or `--offline-tiny-vit` | Both expose $197 \times D$ token sequences (`[CLS]` + $14 \times 14$ spatial patches) |
| **Primary Inverter (VIPER)** | `InverseViT` (24L, 16H, 303.10M params) | `InverseViT` (default 4L quickstart; configurable via `--inverter-layers`) | Token-symmetric pre-norm self-attention stack + linear `PixelDecoder` |
| **Baseline Inverters** | `SaraDecoder` (5.93M params), `BaselineInverseNet` / UpConv (1.86M params) | `--inverter sara` or `--inverter upconv` | Exact `state_dict`-compatible modules included in `viper_playground/models.py` |
| **Public / Benchmark Datasets** | OpenImages (70k train / 2,048 val), ImageNet-1K (1,024 controlled eval), CelebA (40-attribute multi-label), FGVC-Aircraft (100-variant, 3,333 test), Kaggle Cats vs. Dogs | Built-in **Synthetic Geometric Primitives** generator (zero download) or any local RGB folder via `--image-dir` | Synthetic images contain 15–40 random polygons, ellipses, rectangles, and lines on a clean background (Scenario B) |

### Key Paper Highlights (ViT-Large, Controlled Evaluation)

| Benchmark & Condition | Model | MSE ($\downarrow$) | PSNR dB ($\uparrow$) | SSIM ($\uparrow$) | LPIPS ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ImageNet-1K (Scenario A, Public)** | **VIPER** | **0.0037** | **24.57** | **0.7752** | **0.2170** |
| | SARA Decoder (matched loss) | 0.0096 | 20.58 | 0.5845 | 0.3726 |
| | UpConv | 0.0317 | 15.28 | 0.3445 | 0.5754 |
| **FGVC-Aircraft (Scenario A, Public)** | **VIPER** | **0.0029** | **25.66** | **0.8559** | **0.1631** |
| | SARA Decoder (matched loss) | 0.0065 | 22.01 | 0.7223 | 0.3244 |
| **FGVC-Aircraft (Scenario C, Private FT)** | **VIPER** | **0.0056** | **22.92** | **0.8173** | **0.2563** |
| | SARA Decoder (matched loss) | 0.0127 | 19.34 | 0.6403 | 0.4479 |

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/KyleMao2023/VIPER.git
cd VIPER
pip install -r requirements.txt
```

### 2. Fast End-to-End Playground Demo (Scenario A/B + Scenario C Transfer)

Run out-of-the-box using the built-in zero-download **Synthetic Geometric Primitives** generator. The script caches public-backbone tokens, trains an inverter, simulates a privately fine-tuned downstream ViT (Scenario C), runs zero-query transfer inversion with the frozen public inverter, prints MSE/PSNR/SSIM/LPIPS plus representation drift, and saves `summary.json`, `inverter.pt`, and a side-by-side visual grid (`Original | Public Recon | Private Transfer Recon`) to `comparison_grid.png`:

```bash
# Quickstart with ViT-Base (fast on a single GPU or CPU)
python playground_demo.py \
  --backbone google/vit-base-patch16-224 \
  --inverter viper \
  --inverter-layers 4 \
  --train-samples 256 \
  --eval-samples 16 \
  --epochs 10 \
  --finetune-steps 20 \
  --output-dir outputs/demo_vit_base
```

**Other useful modes:**

```bash
# Instant offline smoke test (no Hugging Face or VGG weight downloads required)
python playground_demo.py \
  --offline-tiny-vit \
  --train-samples 64 \
  --eval-samples 8 \
  --epochs 5 \
  --finetune-steps 10 \
  --no-lpips \
  --output-dir outputs/demo_offline

# Compare with SARA Decoder or UpConv baseline
python playground_demo.py --backbone google/vit-base-patch16-224 --inverter sara --output-dir outputs/demo_sara
python playground_demo.py --backbone google/vit-base-patch16-224 --inverter upconv --output-dir outputs/demo_upconv

# Evaluate on your own RGB image folder (Scenario B cross-domain or split train/eval)
python playground_demo.py \
  --backbone google/vit-base-patch16-224 \
  --image-dir path/to/your_images \
  --output-dir outputs/demo_custom

# Full paper backbone & inverter configuration (ViT-Large + 24-layer VIPER)
python playground_demo.py \
  --backbone google/vit-large-patch16-224 \
  --inverter viper \
  --inverter-layers 24 \
  --inverter-heads 16 \
  --lr 1e-4 \
  --output-dir outputs/demo_vit_large
```

### 3. Invert Custom Images with a Saved Checkpoint

```bash
python infer.py \
  --backbone google/vit-base-patch16-224 \
  --checkpoint outputs/demo_vit_base/inverter.pt \
  --image-dir path/to/test_images \
  --save-individual \
  --output-dir outputs/custom_infer
```

`infer.py` supports both Playground checkpoint bundles (`inverter.pt`) and plain PyTorch `state_dict` checkpoints (supply `--inverter`, `--inverter-layers`, and `--inverter-heads` when loading a plain `state_dict`).

### 4. Interactive Notebook

Launch the step-by-step interactive notebook:

```bash
jupyter notebook playground.ipynb
```

---

## Architecture & Feature Interface Overview

### Inversion Architectures (`viper_playground/models.py`)

All three patch-token inverters accept either the full $197 \times D$ sequence (automatically dropping the `[CLS]` token at index `0`) or the $196 \times D$ spatial patch sequence, and output $[-1, 1]$-normalized $224 \times 224 \times 3$ RGB tensors:

- **`InverseViT` (VIPER)**: `LayerNorm` $\to$ $L$ pre-norm multi-head self-attention + GELU MLP blocks (`InverseBlock`) $\to$ `LayerNorm` $\to$ `PixelDecoder` (linear projection to $16 \times 16 \times 3$ patches + `nn.Fold`).
- **`SaraDecoder`**: Token-wise linear projection $\to$ reshape to $14 \times 14 \times D$ $\to$ four `ConvTranspose2d` + `BatchNorm2d` + `GELU` upsampling stages ($256 \to 128 \to 64 \to 32$) $\to$ $3 \times 3$ `Conv2d` to RGB.
- **`BaselineInverseNet` (UpConv)**: Two-layer token-wise MLP $\to$ spatial patch assembly $\to$ three $3 \times 3$ `Conv2d` layers with `Tanh` output.

### Multi-Scale Composite Objective (`viper_playground/losses.py`)

Images are normalized with $\mu = (0.5, 0.5, 0.5)$ and $\sigma = (0.5, 0.5, 0.5)$ to $[-1, 1]$. VIPER optimizes:

$$\mathcal{L}_{\text{base}}(\mathbf{x}, \mathbf{x}') = \mathcal{L}_{\mathrm{L1}}(\mathbf{x}, \mathbf{x}') + \mathcal{L}_{\mathrm{MSE}}(\mathbf{x}, \mathbf{x}') + 0.15\,\mathcal{L}_{\mathrm{LPIPS}}(\mathbf{x}, \mathbf{x}')$$

If `lpips` or pre-trained VGG weights are unavailable in an offline environment, `CompositeInversionLoss` warns and gracefully falls back to $\mathcal{L}_{\mathrm{L1}} + \mathcal{L}_{\mathrm{MSE}}$.

### Explicit Feature Interfaces (`viper_playground/features.py`)

Hugging Face ViT encoders expose two distinct final token interfaces, both explicitly supported via `extract_vit_tokens(..., interface=...)`:

- `encoder_pre_final_ln` (**default**, `outputs.hidden_states[-1]`): Output of the final Transformer encoder block *before* `vit.layernorm` (used in the controlled Scenario A and FGVC-Aircraft transfer evaluations).
- `last_hidden_state_post_final_ln` (`outputs.last_hidden_state`): Output *after* `vit.layernorm` (used in the CelebA Scenario C defense suite).

---

## Repository Layout

```text
.
├── playground_demo.py         # End-to-end Scenario A/B + Scenario C transfer CLI
├── infer.py                   # Standalone inference CLI for custom RGB folders
├── playground.ipynb           # Interactive Jupyter notebook walkthrough
├── viper_playground/
│   ├── __init__.py
│   ├── models.py              # InverseViT (VIPER), SaraDecoder, BaselineInverseNet (UpConv)
│   ├── features.py            # Explicit ViT token extraction interfaces
│   ├── losses.py              # CompositeInversionLoss (L1 + MSE + 0.15 * LPIPS)
│   ├── metrics.py             # Per-image MSE, PSNR, SSIM, and optional LPIPS
│   └── synthetic_data.py      # Scenario B geometric primitives generator & ImageFolderDataset
├── tests/
│   └── test_playground.py     # Unit and fast end-to-end verification tests
├── requirements.txt
└── LICENSE
```

Run the test suite with:

```bash
pytest -v
```

---

## Citation

If you find this work or playground useful in your research, please cite:

```bibtex
@article{mao2026viper,
  title   = {Token-level Privacy Leakage: Transferable Model Inversion Against Vision Transformers in Collaborative Inference},
  author  = {Mao, Dunkai and Wang, Dong and Ren, Yizhi},
  journal = {Information Sciences},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
