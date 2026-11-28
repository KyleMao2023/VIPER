"""Composite multi-scale reconstruction loss used by VIPER.

Implements Eq. (2) of the paper:
    L_base(x, x') = lambda_1 * L1(x, x') + lambda_2 * MSE(x, x') + lambda_3 * LPIPS(x, x')
with default weights (1.0, 1.0, 0.15) on images normalized to [-1, 1].
"""

import warnings
from typing import Dict, Optional, Tuple

import torch
from torch import nn


def load_lpips_model(
    device: Optional[torch.device] = None,
    net: str = "vgg",
) -> Optional[nn.Module]:
    """Load a frozen LPIPS perceptual network, returning None if unavailable offline."""
    try:
        import lpips
    except ImportError:
        warnings.warn(
            "Package 'lpips' is not installed; falling back to L1 + MSE without LPIPS.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    try:
        model = lpips.LPIPS(net=net, version="0.1", verbose=False)
    except Exception as exc:
        warnings.warn(
            f"Could not initialize LPIPS ({type(exc).__name__}: {exc}); "
            "falling back to L1 + MSE without LPIPS.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    model.requires_grad_(False)
    model.eval()
    if device is not None:
        model = model.to(device)
    return model


class CompositeInversionLoss(nn.Module):
    """Multi-scale composite loss: L1 + MSE + 0.15 * LPIPS (with graceful fallback)."""

    def __init__(
        self,
        l1_weight: float = 1.0,
        mse_weight: float = 1.0,
        lpips_weight: float = 0.15,
        use_lpips: bool = True,
        lpips_net: str = "vgg",
        perceptual_model: Optional[nn.Module] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.mse_weight = float(mse_weight)
        self.lpips_weight = float(lpips_weight)
        self.use_lpips_requested = bool(use_lpips)

        if perceptual_model is not None:
            perceptual_model.requires_grad_(False)
            perceptual_model.eval()
            self.perceptual: Optional[nn.Module] = perceptual_model
        elif use_lpips and lpips_weight > 0.0:
            self.perceptual = load_lpips_model(device=device, net=lpips_net)
        else:
            self.perceptual = None

    @property
    def lpips_active(self) -> bool:
        """Whether the perceptual LPIPS branch is active."""
        return self.perceptual is not None and self.lpips_weight > 0.0

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, Optional[float]]]:
        """Compute composite loss on [-1, 1]-normalized BCHW RGB tensors."""
        pred_f = prediction.float()
        targ_f = target.float()

        l1 = (pred_f - targ_f).abs().mean()
        mse = (pred_f - targ_f).square().mean()
        total = self.l1_weight * l1 + self.mse_weight * mse

        lpips_val: Optional[float] = None
        if self.lpips_active:
            lpips_loss = self.perceptual(pred_f, targ_f).mean()
            total = total + self.lpips_weight * lpips_loss
            lpips_val = float(lpips_loss.detach().cpu())

        terms: Dict[str, Optional[float]] = {
            "l1": float(l1.detach().cpu()),
            "mse": float(mse.detach().cpu()),
            "lpips": lpips_val,
        }
        return total, terms
