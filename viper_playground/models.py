"""Inversion model architectures for VIPER and patch-token baselines.

Module hierarchies and parameter names match the reference VIPER, SARA Decoder,
and UpConv implementations so checkpoints remain state_dict-compatible.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from torch import nn
from transformers import ViTConfig


class Mlp(nn.Module):
    """Feed-forward network used inside each VIPER inverse transformer block."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(0.0)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class InverseAttention(nn.Module):
    """Multi-head self-attention operating across spatial patch tokens."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(
                f"Hidden dimension ({dim}) must be divisible by attention heads ({heads})."
            )
        self.num_heads = heads
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        head_dim = c // self.num_heads
        q, k, v = [
            layer(x).reshape(b, n, self.num_heads, head_dim).permute(0, 2, 1, 3)
            for layer in (self.q, self.k, self.v)
        ]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class InverseBlock(nn.Module):
    """Pre-norm self-attention block symmetric to a standard ViT encoder layer."""

    def __init__(self, dim: int, heads: int, intermediate: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = InverseAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PixelDecoder(nn.Module):
    """Linear token-to-patch projection followed by spatial patch folding."""

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.proj = nn.Linear(
            config.hidden_size, config.num_channels * (config.patch_size ** 2)
        )
        self.unpatchify = nn.Fold(
            output_size=(config.image_size, config.image_size),
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == self.num_patches + 1:
            x = x[:, 1:]
        if x.shape[1] != self.num_patches:
            raise ValueError(
                f"Token count ({x.shape[1]}) does not match expected patch count ({self.num_patches})."
            )
        return self.unpatchify(self.proj(x).transpose(1, 2))


class InverseViT(nn.Module):
    """VIPER: Token-symmetric self-attention model inverter for Vision Transformers."""

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        self.norm_start = nn.LayerNorm(config.hidden_size)
        self.blocks = nn.ModuleList(
            [
                InverseBlock(
                    config.hidden_size,
                    config.num_attention_heads,
                    config.intermediate_size,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )
        self.norm_end = nn.LayerNorm(config.hidden_size)
        self.decoder = PixelDecoder(config)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.norm_start(tokens)
        for block in self.blocks:
            x = block(x)
        return self.decoder(self.norm_end(x))


class BaselineInverseNet(nn.Module):
    """UpConv baseline: token-wise MLP, spatial patch assembly, and 3-layer CNN."""

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.image_size = config.image_size
        self.num_channels = config.num_channels
        self.num_patches = (config.image_size // config.patch_size) ** 2
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_size, (config.patch_size ** 2) * config.num_channels),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(config.num_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, config.num_channels, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] == self.num_patches + 1:
            tokens = tokens[:, 1:]
        if tokens.shape[1] != self.num_patches:
            raise ValueError(
                f"Token count ({tokens.shape[1]}) does not match baseline patch layout ({self.num_patches})."
            )
        batch = tokens.shape[0]
        grid = self.image_size // self.patch_size
        patches = self.mlp(tokens).view(
            batch, grid, grid, self.num_channels, self.patch_size, self.patch_size
        )
        image = (
            patches.permute(0, 3, 1, 4, 2, 5)
            .contiguous()
            .view(batch, self.num_channels, self.image_size, self.image_size)
        )
        return self.decoder(image)


class SaraDecoder(nn.Module):
    """Convolutional transposed-upsampling decoder adapted from SARA.

    Drops the [CLS] token, projects ordered patch tokens, reshapes them to a
    spatial grid, and upsamples by 16x via four transposed-convolution blocks.
    """

    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        if config.patch_size != 16 or config.image_size % 16 != 0:
            raise ValueError(
                "SaraDecoder requires patch_size=16 and image_size divisible by 16."
            )
        self.embed_dim = config.hidden_size
        self.grid_size = config.image_size // config.patch_size
        self.proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(self.embed_dim, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, config.num_channels, 3, padding=1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        patches = self.grid_size ** 2
        if tokens.ndim != 3 or tokens.shape[-1] != self.embed_dim:
            raise ValueError(
                f"Expected token shape [B, N, {self.embed_dim}], got {tuple(tokens.shape)}."
            )
        if tokens.shape[1] == patches + 1:
            tokens = tokens[:, 1:]
        if tokens.shape[1] != patches:
            raise ValueError(
                f"Token count ({tokens.shape[1]}) does not match SARA spatial layout ({patches})."
            )
        x = (
            self.proj(tokens)
            .transpose(1, 2)
            .reshape(tokens.shape[0], self.embed_dim, self.grid_size, self.grid_size)
        )
        return self.decoder(x)


def init_viper_weights(module: nn.Module) -> None:
    """Apply Xavier-uniform linear and unit/zero LayerNorm initialization for VIPER."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


_KIND_ALIASES = {
    "viper": "viper",
    "self_attention": "viper",
    "sara": "sara",
    "sara_decoder": "sara",
    "upconv": "upconv",
    "mlp_cnn": "upconv",
}


def canonical_inverter_kind(kind: str) -> str:
    """Normalize inverter architecture name to one of {'viper', 'sara', 'upconv'}."""
    normalized = _KIND_ALIASES.get(kind.lower())
    if normalized is None:
        raise ValueError(
            f"Unknown inverter kind {kind!r}. Choose from 'viper', 'sara', or 'upconv'."
        )
    return normalized


def create_inverter(
    config: ViTConfig,
    kind: str = "viper",
    layers: Optional[int] = None,
    heads: Optional[int] = None,
) -> nn.Module:
    """Instantiate an inversion architecture matching a target ViTConfig."""
    cfg = deepcopy(config)
    canonical = canonical_inverter_kind(kind)
    if canonical == "viper":
        if layers is not None:
            if layers < 1:
                raise ValueError("layers must be >= 1")
            cfg.num_hidden_layers = int(layers)
        if heads is not None:
            if heads < 1:
                raise ValueError("heads must be >= 1")
            cfg.num_attention_heads = int(heads)
        model = InverseViT(cfg)
        model.apply(init_viper_weights)
        return model
    if canonical == "sara":
        return SaraDecoder(cfg)
    return BaselineInverseNet(cfg)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Count total (or trainable-only) scalar parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def load_inverter_checkpoint(
    path: Union[str, Path],
    config: Optional[ViTConfig] = None,
    kind: Optional[str] = None,
    layers: Optional[int] = None,
    heads: Optional[int] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load either a playground bundle checkpoint or a plain PyTorch state_dict.

    Returns:
        Tuple of ``(model, metadata)``.
    """
    payload = torch.load(str(Path(path)), map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        state_dict = payload["state_dict"]
        meta = {k: v for k, v in payload.items() if k != "state_dict"}
        if config is None and "backbone_config" in meta:
            config = ViTConfig.from_dict(meta["backbone_config"])
        kind = kind or meta.get("kind", "viper")
        layers = layers if layers is not None else meta.get("layers")
        heads = heads if heads is not None else meta.get("heads")
    elif isinstance(payload, dict) and all(isinstance(v, torch.Tensor) for v in payload.values()):
        state_dict = payload
        meta = {}
        kind = kind or "viper"
    else:
        raise ValueError(
            f"Unsupported checkpoint format at {path}: expected a state_dict or bundle dict."
        )

    if config is None:
        raise ValueError(
            "A ViTConfig must be supplied when loading a plain state_dict checkpoint."
        )

    model = create_inverter(config, kind=kind, layers=layers, heads=heads)
    model.load_state_dict(state_dict, strict=True)
    return model, meta
