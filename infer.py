#!/usr/bin/env python3
"""Standalone inference script to invert custom RGB images with a trained VIPER checkpoint.

Example usage:
    python infer.py \
        --backbone google/vit-base-patch16-224 \
        --checkpoint outputs/playground_run/inverter.pt \
        --image-dir path/to/images \
        --output-dir outputs/custom_infer
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from transformers import ViTConfig, ViTForImageClassification

from viper_playground import (
    FEATURE_INTERFACES,
    ImageFolderDataset,
    ReconstructionMetrics,
    extract_vit_tokens,
    load_inverter_checkpoint,
    load_lpips_model,
    summarize_metrics,
    to_unit_interval,
)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Invert a folder of custom RGB images using a ViT backbone and saved inverter checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default="google/vit-base-patch16-224",
        help="Hugging Face ViT model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--offline-tiny-vit",
        action="store_true",
        help="Instantiate an offline tiny ViT from checkpoint metadata (for local smoke tests).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved inverter.pt bundle or plain PyTorch state_dict.",
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        required=True,
        help="Directory containing RGB images to reconstruct.",
    )
    parser.add_argument(
        "--inverter",
        type=str,
        choices=("viper", "sara", "upconv"),
        default=None,
        help="Inverter architecture (auto-detected for playground bundles; required for plain state_dicts).",
    )
    parser.add_argument(
        "--inverter-layers",
        type=int,
        default=None,
        help="VIPER layer count (auto-detected for playground bundles).",
    )
    parser.add_argument(
        "--inverter-heads",
        type=int,
        default=None,
        help="VIPER attention head count (auto-detected for playground bundles).",
    )
    parser.add_argument(
        "--feature-interface",
        type=str,
        choices=FEATURE_INTERFACES,
        default=None,
        help="Token extraction interface (defaults to checkpoint metadata or 'encoder_pre_final_ln').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on the number of images processed.",
    )
    parser.add_argument(
        "--num-vis",
        type=int,
        default=8,
        help="Maximum number of rows shown in reconstructions_grid.png.",
    )
    parser.add_argument(
        "--save-individual",
        action="store_true",
        help="Save each reconstructed image as an individual PNG inside output-dir/reconstructions/.",
    )
    lpips_group = parser.add_mutually_exclusive_group()
    lpips_group.add_argument(
        "--use-lpips",
        dest="use_lpips",
        action="store_true",
        help="Compute VGG-LPIPS when available (default).",
    )
    lpips_group.add_argument(
        "--no-lpips",
        dest="use_lpips",
        action="store_false",
        help="Skip VGG-LPIPS evaluation.",
    )
    parser.set_defaults(use_lpips=True)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device ('auto', 'cuda', 'cpu').",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/infer_run",
        help="Output directory for reconstructions_grid.png and metrics.json.",
    )
    return parser.parse_args(argv)


def save_pair_grid(
    originals: torch.Tensor,
    recons: torch.Tensor,
    rows: Sequence[Dict[str, Optional[float]]],
    names: Sequence[str],
    output_path: Path,
    max_rows: int = 8,
) -> None:
    n = min(len(originals), max_rows)
    fig, axes = plt.subplots(n, 2, figsize=(6.8, 3.1 * n), squeeze=False)
    for i in range(n):
        axes[i, 0].imshow(np.clip(originals[i].permute(1, 2, 0).numpy(), 0.0, 1.0))
        axes[i, 0].axis("off")
        axes[i, 0].set_title(f"Original: {names[i]}", fontsize=9)

        axes[i, 1].imshow(np.clip(recons[i].permute(1, 2, 0).numpy(), 0.0, 1.0))
        axes[i, 1].axis("off")
        m = rows[i]
        axes[i, 1].set_title(f"Reconstruction (PSNR {m['psnr']:.2f} dB | SSIM {m['ssim']:.3f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Peek at checkpoint metadata if offline_tiny_vit is requested
    backbone: ViTForImageClassification
    if args.offline_tiny_vit:
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "backbone_config" in raw:
            vit_cfg = ViTConfig.from_dict(raw["backbone_config"])
        else:
            vit_cfg = ViTConfig(
                image_size=224,
                patch_size=16,
                num_channels=3,
                hidden_size=192,
                num_hidden_layers=4,
                num_attention_heads=3,
                intermediate_size=768,
                num_labels=4,
            )
        backbone = ViTForImageClassification(vit_cfg).to(device).eval()
    else:
        backbone = ViTForImageClassification.from_pretrained(args.backbone).to(device).eval()

    inverter, meta = load_inverter_checkpoint(
        args.checkpoint,
        config=backbone.config,
        kind=args.inverter,
        layers=args.inverter_layers,
        heads=args.inverter_heads,
        map_location="cpu",
    )
    inverter = inverter.to(device).eval()

    interface = args.feature_interface or meta.get("feature_interface", "encoder_pre_final_ln")
    dataset = ImageFolderDataset(
        args.image_dir,
        image_size=int(backbone.config.image_size),
        max_images=args.max_images,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    perceptual = load_lpips_model(device=device) if args.use_lpips else None
    evaluator = ReconstructionMetrics(perceptual=perceptual)

    orig_list: List[torch.Tensor] = []
    recon_list: List[torch.Tensor] = []
    metric_rows: List[Dict[str, Optional[float]]] = []

    with torch.inference_mode():
        for images, _ in loader:
            images = images.to(device)
            tokens = extract_vit_tokens(backbone, images, interface=interface)
            preds = inverter(tokens)
            orig_01 = to_unit_interval(images)
            pred_01 = to_unit_interval(preds)
            metric_rows.extend(evaluator.compute(orig_01, pred_01))
            orig_list.append(orig_01.detach().cpu())
            recon_list.append(pred_01.detach().cpu())

    originals = torch.cat(orig_list, dim=0)
    recons = torch.cat(recon_list, dim=0)
    summary = summarize_metrics(metric_rows)

    names = [p.name for p in dataset.paths]
    grid_path = out_dir / "reconstructions_grid.png"
    save_pair_grid(originals, recons, metric_rows, names, grid_path, max_rows=args.num_vis)

    if args.save_individual:
        indiv_dir = out_dir / "reconstructions"
        indiv_dir.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(names):
            arr = (recons[idx].permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(indiv_dir / f"{Path(name).stem}_recon.png")

    report = {
        "backbone": "offline-tiny-vit" if args.offline_tiny_vit else args.backbone,
        "checkpoint": str(args.checkpoint),
        "feature_interface": interface,
        "num_images": len(names),
        "summary": summary,
        "per_image": [
            {"file": name, **row}
            for name, row in zip(names, metric_rows)
        ],
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lpips_str = (
        f" | LPIPS={summary['lpips']['mean']:.4f}"
        if summary["lpips"] is not None
        else ""
    )
    print(
        f"Reconstructed {len(names)} images -> "
        f"MSE={summary['mse']['mean']:.4f} | "
        f"PSNR={summary['psnr']['mean']:.2f} dB | "
        f"SSIM={summary['ssim']['mean']:.4f}{lpips_str}"
    )
    print(f"Saved grid to {grid_path.resolve()} and metrics to {metrics_path.resolve()}")
    return report


if __name__ == "__main__":
    main()
