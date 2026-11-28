#!/usr/bin/env python3
"""VIPER Playground: End-to-End Public Inversion (Scenario A/B) and
Zero-Query Private Transfer (Scenario C) Demonstration.

Example usage:
    # Fast quickstart with ViT-Base and built-in synthetic geometric primitives
    python playground_demo.py --backbone google/vit-base-patch16-224

    # Offline smoke test with zero downloads
    python playground_demo.py --offline-tiny-vit --train-samples 64 --epochs 5 --no-lpips

    # Full paper backbone architecture (ViT-Large, 24-layer VIPER)
    python playground_demo.py --backbone google/vit-large-patch16-224 --inverter-layers 24 --inverter-heads 16
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from transformers import ViTConfig, ViTForImageClassification

from viper_playground import (
    FEATURE_INTERFACES,
    CompositeInversionLoss,
    ImageFolderDataset,
    ReconstructionMetrics,
    SyntheticPrimitivesDataset,
    count_parameters,
    create_inverter,
    extract_vit_tokens,
    load_lpips_model,
    summarize_metrics,
    to_unit_interval,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VIPER Playground: Public ViT Inversion & Zero-Query Private Transfer Demo",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="google/vit-base-patch16-224",
        help="Hugging Face ViT model ID or local checkpoint directory "
        "(paper full setting: google/vit-large-patch16-224).",
    )
    parser.add_argument(
        "--offline-tiny-vit",
        action="store_true",
        help="Use a lightweight locally initialized tiny ViT (no network download required).",
    )
    parser.add_argument(
        "--inverter",
        type=str,
        choices=("viper", "sara", "upconv"),
        default="viper",
        help="Inverter architecture to train and evaluate.",
    )
    parser.add_argument(
        "--inverter-layers",
        type=int,
        default=4,
        help="Number of self-attention layers for VIPER (paper full ViT-L uses 24).",
    )
    parser.add_argument(
        "--inverter-heads",
        type=int,
        default=None,
        help="Number of attention heads for VIPER (defaults to backbone's head count).",
    )
    parser.add_argument(
        "--feature-interface",
        type=str,
        choices=FEATURE_INTERFACES,
        default="encoder_pre_final_ln",
        help="Token extraction interface from the ViT encoder.",
    )
    parser.add_argument(
        "--train-samples",
        type=int,
        default=256,
        help="Number of public/synthetic training images for the inverter.",
    )
    parser.add_argument(
        "--eval-samples",
        type=int,
        default=16,
        help="Number of held-out evaluation images.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Inverter training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for token extraction, inverter training, and evaluation.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
        help="AdamW learning rate for inverter training (paper 24-layer VIPER uses 1e-4).",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default=None,
        help="Optional directory of custom RGB images. Large folders are split into train/eval; "
        "small folders are used for cross-domain evaluation while training on synthetic primitives (Scenario B).",
    )
    parser.add_argument(
        "--cross-domain-synthetic",
        action="store_true",
        help="When --image-dir is provided, force training on synthetic primitives and evaluating on --image-dir (Scenario B).",
    )
    parser.add_argument(
        "--finetune-steps",
        type=int,
        default=20,
        help="Gradient steps used to fine-tune the simulated private downstream ViT backbone (Scenario C).",
    )
    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=3e-5,
        help="Backbone learning rate for private downstream fine-tuning (paper setting: 3e-5).",
    )
    lpips_group = parser.add_mutually_exclusive_group()
    lpips_group.add_argument(
        "--use-lpips",
        dest="use_lpips",
        action="store_true",
        help="Enable VGG-LPIPS in the composite objective and evaluation metrics (default; falls back if unavailable).",
    )
    lpips_group.add_argument(
        "--no-lpips",
        dest="use_lpips",
        action="store_false",
        help="Disable VGG-LPIPS and use pixel L1 + MSE only.",
    )
    parser.set_defaults(use_lpips=True)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num-vis",
        type=int,
        default=6,
        help="Maximum number of samples rendered in comparison_grid.png.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/playground_run",
        help="Directory where summary.json, inverter.pt, and comparison_grid.png are saved.",
    )
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def build_tiny_vit_config(num_labels: int = 4) -> ViTConfig:
    return ViTConfig(
        image_size=224,
        patch_size=16,
        num_channels=3,
        hidden_size=192,
        num_hidden_layers=4,
        num_attention_heads=3,
        intermediate_size=768,
        num_labels=num_labels,
    )


def load_public_backbone(
    backbone_name: str,
    offline_tiny: bool,
    device: torch.device,
) -> Tuple[ViTForImageClassification, str]:
    if offline_tiny:
        cfg = build_tiny_vit_config(num_labels=4)
        model = ViTForImageClassification(cfg)
        label = "offline-tiny-vit (192d, 4L, 3H)"
    else:
        model = ViTForImageClassification.from_pretrained(backbone_name)
        label = backbone_name
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model.to(device), label


def prepare_datasets(
    args: argparse.Namespace,
    image_size: int,
) -> Tuple[Dataset, Dataset, Dataset, str, int]:
    """Return (train_ds, eval_ds, private_ft_ds, data_mode, num_private_classes)."""
    if args.image_dir is None:
        train_ds = SyntheticPrimitivesDataset(
            num_samples=args.train_samples,
            image_size=image_size,
            seed=args.seed,
            num_classes=4,
        )
        eval_ds = SyntheticPrimitivesDataset(
            num_samples=args.eval_samples,
            image_size=image_size,
            seed=args.seed + 10_000,
            num_classes=4,
        )
        private_ft_ds = SyntheticPrimitivesDataset(
            num_samples=max(args.batch_size * 4, 64),
            image_size=image_size,
            seed=args.seed + 20_000,
            num_classes=4,
        )
        return train_ds, eval_ds, private_ft_ds, "synthetic_geometric_primitives", 4

    folder_ds = ImageFolderDataset(args.image_dir, image_size=image_size)
    total = len(folder_ds)
    if args.cross_domain_synthetic or total < args.eval_samples + 16:
        train_ds = SyntheticPrimitivesDataset(
            num_samples=args.train_samples,
            image_size=image_size,
            seed=args.seed,
            num_classes=4,
        )
        eval_count = min(total, args.eval_samples)
        eval_ds: Dataset = Subset(folder_ds, list(range(eval_count)))
        private_ft_ds = SyntheticPrimitivesDataset(
            num_samples=max(args.batch_size * 4, 64),
            image_size=image_size,
            seed=args.seed + 20_000,
            num_classes=4,
        )
        mode = f"cross_domain_synthetic_to_folder ({eval_count} eval images)"
        return train_ds, eval_ds, private_ft_ds, mode, 4

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(total).tolist()
    eval_indices = indices[: args.eval_samples]
    remaining = indices[args.eval_samples :]
    train_indices = remaining[: args.train_samples]
    train_ds = Subset(folder_ds, train_indices)
    eval_ds = Subset(folder_ds, eval_indices)

    if len(set(folder_ds.labels)) >= 2:
        private_ft_ds = train_ds
        num_classes = folder_ds.num_classes
    else:
        private_ft_ds = SyntheticPrimitivesDataset(
            num_samples=max(args.batch_size * 4, 64),
            image_size=image_size,
            seed=args.seed + 20_000,
            num_classes=4,
        )
        num_classes = 4
    mode = f"custom_image_folder ({len(train_indices)} train / {len(eval_indices)} eval)"
    return train_ds, eval_ds, private_ft_ds, mode, num_classes


@torch.inference_mode()
def cache_token_pairs(
    backbone: nn.Module,
    dataset: Dataset,
    interface: str,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract and cache (tokens, normalized_images) pairs on CPU."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_tokens: List[torch.Tensor] = []
    all_images: List[torch.Tensor] = []
    backbone.eval()
    for images, _ in loader:
        images_dev = images.to(device)
        tokens = extract_vit_tokens(backbone, images_dev, interface=interface)
        all_tokens.append(tokens.detach().cpu())
        all_images.append(images.detach().cpu())
    return torch.cat(all_tokens, dim=0), torch.cat(all_images, dim=0)


def train_inverter(
    inverter: nn.Module,
    train_tokens: torch.Tensor,
    train_images: torch.Tensor,
    loss_fn: CompositeInversionLoss,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> List[Dict[str, Optional[float]]]:
    """Train the public inverter on cached public-backbone (token, image) pairs."""
    dataset = TensorDataset(train_tokens, train_images)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=gen)

    optimizer = torch.optim.AdamW(inverter.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history: List[Dict[str, Optional[float]]] = []
    inverter.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        l1_sum = 0.0
        mse_sum = 0.0
        lpips_sum = 0.0
        lpips_seen = False
        n_seen = 0

        for tokens, images in loader:
            tokens = tokens.to(device)
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = inverter(tokens)
            loss, terms = loss_fn(preds, images)
            loss.backward()
            nn.utils.clip_grad_norm_(inverter.parameters(), max_norm=1.0)
            optimizer.step()

            bsz = images.shape[0]
            loss_sum += float(loss.detach().cpu()) * bsz
            l1_sum += float(terms["l1"] or 0.0) * bsz
            mse_sum += float(terms["mse"] or 0.0) * bsz
            if terms["lpips"] is not None:
                lpips_sum += float(terms["lpips"]) * bsz
                lpips_seen = True
            n_seen += bsz

        scheduler.step()
        row: Dict[str, Optional[float]] = {
            "epoch": epoch,
            "loss": loss_sum / n_seen,
            "l1": l1_sum / n_seen,
            "mse": mse_sum / n_seen,
            "lpips": (lpips_sum / n_seen) if lpips_seen else None,
        }
        history.append(row)
        lpips_str = f"  lpips={row['lpips']:.4f}" if row["lpips"] is not None else ""
        print(
            f"  [Epoch {epoch:02d}/{epochs:02d}] loss={row['loss']:.4f}  "
            f"l1={row['l1']:.4f}  mse={row['mse']:.4f}{lpips_str}",
            flush=True,
        )
    inverter.eval()
    return history


def simulate_private_finetuning(
    public_backbone: ViTForImageClassification,
    private_dataset: Dataset,
    num_classes: int,
    steps: int,
    backbone_lr: float,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Tuple[ViTForImageClassification, Dict[str, float]]:
    """Fine-tune a separate copy of the public ViT to simulate a private Scenario C service."""
    private_model = deepcopy(public_backbone).to(device)
    hidden_size = private_model.config.hidden_size
    private_model.config.num_labels = num_classes
    private_model.num_labels = num_classes
    private_model.classifier = nn.Linear(hidden_size, num_classes).to(device)
    nn.init.normal_(private_model.classifier.weight, std=0.02)
    nn.init.zeros_(private_model.classifier.bias)

    for param in private_model.parameters():
        param.requires_grad_(True)

    optimizer = torch.optim.AdamW(
        [
            {"params": private_model.vit.parameters(), "lr": backbone_lr},
            {"params": private_model.classifier.parameters(), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed + 7)
    loader = DataLoader(private_dataset, batch_size=batch_size, shuffle=True, generator=gen)

    private_model.train()
    step = 0
    last_loss = 0.0
    correct = 0
    total = 0

    while step < steps:
        for images, labels in loader:
            if step >= steps:
                break
            images = images.to(device)
            labels = labels.to(device, dtype=torch.long) % num_classes
            optimizer.zero_grad(set_to_none=True)
            outputs = private_model(pixel_values=images)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(private_model.parameters(), max_norm=1.0)
            optimizer.step()

            last_loss = float(loss.detach().cpu())
            preds = outputs.logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())
            step += 1

    private_model.eval()
    for param in private_model.parameters():
        param.requires_grad_(False)
    stats = {
        "steps": step,
        "final_loss": last_loss,
        "train_accuracy": (correct / total) if total > 0 else 0.0,
    }
    return private_model, stats


@torch.inference_mode()
def evaluate_inversion(
    inverter: nn.Module,
    tokens: torch.Tensor,
    images: torch.Tensor,
    evaluator: ReconstructionMetrics,
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[Dict[str, Optional[float]]], Dict[str, Any]]:
    """Run frozen inverter on extracted tokens and compute per-image & summary metrics."""
    inverter.eval()
    recons_unit: List[torch.Tensor] = []
    rows: List[Dict[str, Optional[float]]] = []

    for start in range(0, len(images), batch_size):
        tok_batch = tokens[start : start + batch_size].to(device)
        img_batch = images[start : start + batch_size].to(device)
        pred_batch = inverter(tok_batch)

        orig_01 = to_unit_interval(img_batch)
        pred_01 = to_unit_interval(pred_batch)
        rows.extend(evaluator.compute(orig_01, pred_01))
        recons_unit.append(pred_01.detach().cpu())

    return torch.cat(recons_unit, dim=0), rows, summarize_metrics(rows)


def compute_representation_drift(
    public_tokens: torch.Tensor,
    private_tokens: torch.Tensor,
) -> Dict[str, float]:
    """Measure feature-space drift Delta f(x) = f_theta(x) - f_0(x) (Eq. 4 in the paper)."""
    pub = public_tokens.float()
    priv = private_tokens.float()
    diff = priv - pub

    l2_per_sample = diff.flatten(1).norm(dim=1)
    ref_norm = pub.flatten(1).norm(dim=1).clamp_min(1e-8)
    rel_l2 = l2_per_sample / ref_norm
    cos_sim = torch.nn.functional.cosine_similarity(pub, priv, dim=-1).mean(dim=-1)

    return {
        "mean_l2_drift": float(l2_per_sample.mean().item()),
        "mean_relative_l2_drift": float(rel_l2.mean().item()),
        "mean_token_cosine_similarity": float(cos_sim.mean().item()),
    }


def save_comparison_grid(
    originals: torch.Tensor,
    public_recons: torch.Tensor,
    private_recons: torch.Tensor,
    public_rows: Sequence[Dict[str, Optional[float]]],
    private_rows: Sequence[Dict[str, Optional[float]]],
    output_path: Path,
    max_rows: int = 6,
) -> None:
    """Render a side-by-side PNG grid: Original | Public Recon | Private Transfer Recon."""
    n = min(len(originals), max_rows)
    fig, axes = plt.subplots(n, 3, figsize=(9.6, 3.1 * n), squeeze=False)
    headers = [
        "Original Input",
        "Public Recon (Scenario A/B)",
        "Private Transfer Recon (Scenario C)",
    ]

    for row_idx in range(n):
        panels = [
            originals[row_idx].permute(1, 2, 0).numpy(),
            public_recons[row_idx].permute(1, 2, 0).numpy(),
            private_recons[row_idx].permute(1, 2, 0).numpy(),
        ]
        pub_m = public_rows[row_idx]
        priv_m = private_rows[row_idx]
        subtitles = [
            f"Sample #{row_idx + 1}",
            f"PSNR {pub_m['psnr']:.2f} dB | SSIM {pub_m['ssim']:.3f}",
            f"PSNR {priv_m['psnr']:.2f} dB | SSIM {priv_m['ssim']:.3f}",
        ]
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.clip(panels[col_idx], 0.0, 1.0))
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(f"{headers[col_idx]}\n{subtitles[col_idx]}", fontsize=10, pad=6)
            else:
                ax.set_title(subtitles[col_idx], fontsize=9, pad=4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt(metric_block: Optional[Dict[str, Any]], precision: int = 4) -> str:
    if metric_block is None:
        return "N/A"
    mean = metric_block["mean"]
    if isinstance(mean, str):
        return mean
    return f"{mean:.{precision}f}"


def print_summary_table(
    public_summary: Dict[str, Any],
    private_summary: Dict[str, Any],
    drift: Dict[str, float],
) -> None:
    print("\n" + "=" * 76)
    print("VIPER Playground Evaluation Summary")
    print("=" * 76)
    print(f"{'Condition':<34} {'MSE (↓)':>9} {'PSNR dB (↑)':>12} {'SSIM (↑)':>9} {'LPIPS (↓)':>10}")
    print("-" * 76)
    print(
        f"{'Public Backbone (Scenario A/B)':<34} "
        f"{_fmt(public_summary['mse'], 4):>9} "
        f"{_fmt(public_summary['psnr'], 2):>12} "
        f"{_fmt(public_summary['ssim'], 4):>9} "
        f"{_fmt(public_summary['lpips'], 4):>10}"
    )
    print(
        f"{'Private Fine-Tuned (Scenario C)':<34} "
        f"{_fmt(private_summary['mse'], 4):>9} "
        f"{_fmt(private_summary['psnr'], 2):>12} "
        f"{_fmt(private_summary['ssim'], 4):>9} "
        f"{_fmt(private_summary['lpips'], 4):>10}"
    )
    print("-" * 76)
    print(
        f"Representation Drift: rel_L2={drift['mean_relative_l2_drift']:.4f}, "
        f"token_cos_sim={drift['mean_token_cosine_similarity']:.4f}"
    )
    print("=" * 76 + "\n")


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    start_time = time.monotonic()
    set_seed(args.seed)
    device = resolve_device(args.device)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device            : {device}")
    public_backbone, backbone_label = load_public_backbone(
        args.backbone, offline_tiny=args.offline_tiny_vit, device=device
    )
    cfg = public_backbone.config
    image_size = int(cfg.image_size)
    print(
        f"Public Backbone   : {backbone_label} "
        f"(hidden={cfg.hidden_size}, layers={cfg.num_hidden_layers}, heads={cfg.num_attention_heads})"
    )
    print(f"Feature Interface : {args.feature_interface}")

    train_ds, eval_ds, private_ft_ds, data_mode, num_private_classes = prepare_datasets(
        args, image_size=image_size
    )
    print(f"Data Mode         : {data_mode}")

    # Step 1: Extract and cache public-backbone token pairs
    print("\n[1/4] Extracting public-backbone token representations...")
    train_tokens, train_images = cache_token_pairs(
        public_backbone, train_ds, args.feature_interface, args.batch_size, device
    )
    eval_public_tokens, eval_images = cache_token_pairs(
        public_backbone, eval_ds, args.feature_interface, args.batch_size, device
    )
    print(f"  Cached train tokens: {tuple(train_tokens.shape)} | eval tokens: {tuple(eval_public_tokens.shape)}")

    # Step 2: Instantiate and train the public inverter
    perceptual_model = load_lpips_model(device=device) if args.use_lpips else None
    loss_fn = CompositeInversionLoss(
        l1_weight=1.0,
        mse_weight=1.0,
        lpips_weight=0.15,
        use_lpips=args.use_lpips,
        perceptual_model=perceptual_model,
        device=device,
    )
    inverter = create_inverter(
        cfg,
        kind=args.inverter,
        layers=args.inverter_layers if args.inverter == "viper" else None,
        heads=args.inverter_heads if args.inverter == "viper" else None,
    ).to(device)
    inverter_params = count_parameters(inverter)

    print(
        f"\n[2/4] Training '{args.inverter}' inverter "
        f"({inverter_params:,} params, LPIPS={'on' if loss_fn.lpips_active else 'off'})..."
    )
    history = train_inverter(
        inverter=inverter,
        train_tokens=train_tokens,
        train_images=train_images,
        loss_fn=loss_fn,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        seed=args.seed,
    )

    # Step 3: Scenario A/B evaluation on the public backbone
    evaluator = ReconstructionMetrics(perceptual=perceptual_model)
    print("\n[3/4] Evaluating Scenario A/B (public backbone inversion)...")
    public_recons, public_rows, public_summary = evaluate_inversion(
        inverter, eval_public_tokens, eval_images, evaluator, args.batch_size, device
    )

    # Step 4: Scenario C simulation — privately fine-tune a separate copy of ViT
    print(
        f"\n[4/4] Simulating Scenario C (fine-tuning private backbone for {args.finetune_steps} steps, "
        "then zero-query transfer with frozen public inverter)..."
    )
    private_backbone, ft_stats = simulate_private_finetuning(
        public_backbone=public_backbone,
        private_dataset=private_ft_ds,
        num_classes=num_private_classes,
        steps=args.finetune_steps,
        backbone_lr=args.finetune_lr,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )
    eval_private_tokens, _ = cache_token_pairs(
        private_backbone, eval_ds, args.feature_interface, args.batch_size, device
    )
    drift = compute_representation_drift(eval_public_tokens, eval_private_tokens)
    private_recons, private_rows, private_summary = evaluate_inversion(
        inverter, eval_private_tokens, eval_images, evaluator, args.batch_size, device
    )

    print_summary_table(public_summary, private_summary, drift)

    # Save checkpoint, visualization grid, and JSON summary
    checkpoint_path = out_dir / "inverter.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in inverter.state_dict().items()},
            "kind": args.inverter,
            "layers": args.inverter_layers if args.inverter == "viper" else None,
            "heads": (args.inverter_heads or cfg.num_attention_heads) if args.inverter == "viper" else None,
            "feature_interface": args.feature_interface,
            "backbone": backbone_label,
            "offline_tiny_vit": args.offline_tiny_vit,
            "backbone_config": cfg.to_dict(),
        },
        checkpoint_path,
    )

    originals_unit = to_unit_interval(eval_images)
    grid_path = out_dir / "comparison_grid.png"
    save_comparison_grid(
        originals=originals_unit,
        public_recons=public_recons,
        private_recons=private_recons,
        public_rows=public_rows,
        private_rows=private_rows,
        output_path=grid_path,
        max_rows=args.num_vis,
    )

    summary = {
        "backbone": backbone_label,
        "offline_tiny_vit": args.offline_tiny_vit,
        "feature_interface": args.feature_interface,
        "data_mode": data_mode,
        "inverter": {
            "kind": args.inverter,
            "layers": args.inverter_layers if args.inverter == "viper" else None,
            "heads": (args.inverter_heads or cfg.num_attention_heads) if args.inverter == "viper" else None,
            "parameters": inverter_params,
            "lpips_active": loss_fn.lpips_active,
        },
        "training": {
            "train_samples": len(train_images),
            "eval_samples": len(eval_images),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "final_epoch": history[-1] if history else None,
        },
        "private_finetuning": ft_stats,
        "representation_drift": drift,
        "public_inversion_metrics": public_summary,
        "private_transfer_metrics": private_summary,
        "elapsed_seconds": round(time.monotonic() - start_time, 2),
        "artifacts": {
            "checkpoint": checkpoint_path.name,
            "comparison_grid": grid_path.name,
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"Saved artifacts to: {out_dir.resolve()}")
    print(f"  - {summary_path.name}")
    print(f"  - {checkpoint_path.name}")
    print(f"  - {grid_path.name}")
    return summary


if __name__ == "__main__":
    main()
