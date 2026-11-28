"""Per-image reconstruction metrics (MSE, PSNR, SSIM, and optional LPIPS)."""

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from skimage.metrics import structural_similarity


def _validate_images(image: torch.Tensor) -> None:
    if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
        raise ValueError("Images must be floating-point BCHW RGB tensors.")
    if image.shape[0] == 0 or min(image.shape[2:]) < 1:
        raise ValueError("Images must be non-empty.")
    if not torch.isfinite(image).all():
        raise ValueError("Images must contain only finite values.")


def to_unit_interval(
    image: torch.Tensor,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """Invert channel normalization and clip RGB pixel values to [0, 1]."""
    _validate_images(image)
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in (*mean, *std))
        or min(std) <= 0
    ):
        raise ValueError("Normalization requires three finite means and positive stds.")
    means = image.new_tensor(mean).view(1, 3, 1, 1)
    scales = image.new_tensor(std).view(1, 3, 1, 1)
    return (image * scales + means).clamp(0.0, 1.0)


class ReconstructionMetrics:
    """Evaluate per-image MSE, PSNR, SSIM, and optional LPIPS on [0, 1] RGB tensors."""

    def __init__(self, perceptual: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None) -> None:
        self.perceptual = perceptual

    @torch.inference_mode()
    def compute(
        self,
        original: torch.Tensor,
        reconstruction: torch.Tensor,
    ) -> List[Dict[str, Optional[float]]]:
        """Return a list of per-image metric dictionaries."""
        _validate_images(original)
        _validate_images(reconstruction)
        if original.shape != reconstruction.shape:
            raise ValueError("Original and reconstruction tensor shapes must match.")
        if min(original.shape[2:]) < 7:
            raise ValueError("Image height and width must be >= 7 for SSIM.")
        if (
            original.min() < 0.0
            or original.max() > 1.0
            or reconstruction.min() < 0.0
            or reconstruction.max() > 1.0
        ):
            raise ValueError("Metric inputs must lie in [0, 1].")

        orig_np = original.detach().cpu().numpy()
        recon_np = reconstruction.detach().cpu().numpy()

        lpips_scores: List[Optional[float]] = [None] * len(orig_np)
        if self.perceptual is not None:
            first_param = (
                next(self.perceptual.parameters(), None)
                if hasattr(self.perceptual, "parameters")
                else None
            )
            device = first_param.device if first_param is not None else original.device
            vals = self.perceptual(
                (original * 2.0 - 1.0).to(device),
                (reconstruction * 2.0 - 1.0).to(device),
            ).reshape(-1)
            if len(vals) != len(orig_np) or not torch.isfinite(vals).all():
                raise ValueError("LPIPS must produce one finite scalar per image.")
            lpips_scores = [float(v) for v in vals.detach().cpu().tolist()]

        rows: List[Dict[str, Optional[float]]] = []
        for idx, (x, y) in enumerate(zip(orig_np, recon_np)):
            mse = float(np.mean((x - y) ** 2))
            psnr = -10.0 * math.log10(mse) if mse > 0.0 else float("inf")
            ssim = float(
                structural_similarity(
                    x.transpose(1, 2, 0),
                    y.transpose(1, 2, 0),
                    data_range=1.0,
                    channel_axis=-1,
                )
            )
            rows.append(
                {
                    "mse": mse,
                    "psnr": psnr,
                    "ssim": ssim,
                    "lpips": lpips_scores[idx],
                }
            )
        return rows


def _summarize_scalar(values: Iterable[float]) -> Dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0 or np.isnan(arr).any() or np.isneginf(arr).any():
        raise ValueError("Cannot summarize empty, NaN, or -inf metric arrays.")
    inf_count = int(np.isposinf(arr).sum())
    return {
        "n": int(arr.size),
        "mean": "Infinity" if inf_count else float(arr.mean()),
        "std": None if inf_count else (float(arr.std(ddof=1)) if arr.size > 1 else 0.0),
        "positive_infinity_count": inf_count,
    }


def summarize_metrics(rows: Sequence[Dict[str, Optional[float]]]) -> Dict[str, Any]:
    """Aggregate per-image reconstruction metrics into a JSON-safe summary dict."""
    if not rows:
        raise ValueError("Cannot summarize an empty list of metric rows.")
    summary: Dict[str, Any] = {
        "n": len(rows),
        "mse": _summarize_scalar(r["mse"] for r in rows),
        "psnr": _summarize_scalar(r["psnr"] for r in rows),
        "ssim": _summarize_scalar(r["ssim"] for r in rows),
    }
    lpips_vals = [r["lpips"] for r in rows if r.get("lpips") is not None]
    if len(lpips_vals) == len(rows):
        summary["lpips"] = _summarize_scalar(lpips_vals)
    else:
        summary["lpips"] = None
    return summary
