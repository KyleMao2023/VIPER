"""Synthetic geometric primitives generator (Scenario B) and custom image dataset.

In Scenario B of the VIPER paper, the adversary trains an inverter solely on
synthetic images containing 15 to 40 randomly placed geometric primitives
(polygons, ellipses, rectangles, and line segments) on a clean background,
containing no natural-image semantic priors.
"""

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Four visually distinct background palettes used to assign meaningful
# synthetic downstream labels when simulating Scenario C fine-tuning.
_PALETTES = (
    ((220, 250), (220, 250), (220, 250)),  # Light neutral
    ((215, 250), (175, 220), (150, 195)),  # Warm sand
    ((155, 195), (195, 235), (225, 252)),  # Cool sky
    ((25, 65), (25, 65), (35, 80)),        # Dark slate
)


def pil_to_normalized_tensor(
    image: Image.Image,
    image_size: int = 224,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> torch.Tensor:
    """Resize a PIL RGB image and normalize it to a CHW float32 tensor in [-1, 1]."""
    rgb = image.convert("RGB")
    if rgb.size != (image_size, image_size):
        rgb = rgb.resize((image_size, image_size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


def generate_synthetic_image(
    image_size: int = 224,
    min_primitives: int = 15,
    max_primitives: int = 40,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    palette_id: Optional[int] = None,
) -> Image.Image:
    """Generate a single synthetic geometric-primitives RGB image.

    Args:
        image_size: Output square resolution in pixels (default 224).
        min_primitives: Minimum number of drawn geometric primitives (default 15).
        max_primitives: Maximum number of drawn geometric primitives (default 40).
        seed: Optional integer seed used when ``rng`` is not provided.
        rng: Optional NumPy random Generator for reproducible sampling.
        palette_id: Optional background palette index in ``[0, 3]``.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    if min_primitives < 1 or max_primitives < min_primitives:
        raise ValueError("Require 1 <= min_primitives <= max_primitives.")

    if palette_id is None:
        palette_id = int(rng.integers(0, len(_PALETTES)))
    ranges = _PALETTES[palette_id % len(_PALETTES)]
    bg_color = tuple(int(rng.integers(lo, hi + 1)) for lo, hi in ranges)

    img = Image.new("RGB", (image_size, image_size), color=bg_color)
    draw = ImageDraw.Draw(img)

    n_primitives = int(rng.integers(min_primitives, max_primitives + 1))
    min_span = max(8, image_size // 18)
    max_span = max(min_span + 4, image_size // 3)

    for _ in range(n_primitives):
        kind = int(rng.integers(0, 4))
        fill_color = tuple(int(c) for c in rng.integers(10, 246, size=3))
        outline_color = tuple(int(c) for c in rng.integers(0, 256, size=3))
        use_outline = bool(rng.random() < 0.35)

        cx = int(rng.integers(0, image_size))
        cy = int(rng.integers(0, image_size))
        w = int(rng.integers(min_span, max_span))
        h = int(rng.integers(min_span, max_span))

        if kind == 0:
            # Filled (and optionally outlined) convex/star-like polygon (3 to 7 vertices)
            n_verts = int(rng.integers(3, 8))
            angles = np.sort(rng.uniform(0.0, 2.0 * np.pi, size=n_verts))
            radii = rng.uniform(0.35, 1.0, size=n_verts)
            pts = [
                (
                    float(cx + r * (w * 0.6) * np.cos(a)),
                    float(cy + r * (h * 0.6) * np.sin(a)),
                )
                for a, r in zip(angles, radii)
            ]
            draw.polygon(pts, fill=fill_color, outline=outline_color if use_outline else None)
        elif kind == 1:
            # Ellipse / circle
            box = [cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2]
            draw.ellipse(
                box,
                fill=fill_color,
                outline=outline_color if use_outline else None,
                width=int(rng.integers(1, 4)) if use_outline else 1,
            )
        elif kind == 2:
            # Rectangle
            box = [cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2]
            draw.rectangle(
                box,
                fill=fill_color,
                outline=outline_color if use_outline else None,
                width=int(rng.integers(1, 4)) if use_outline else 1,
            )
        else:
            # Line segment
            x2 = int(np.clip(cx + rng.integers(-max_span, max_span + 1), 0, image_size - 1))
            y2 = int(np.clip(cy + rng.integers(-max_span, max_span + 1), 0, image_size - 1))
            draw.line([(cx, cy), (x2, y2)], fill=fill_color, width=int(rng.integers(2, 7)))

    return img


class SyntheticPrimitivesDataset(Dataset):
    """Reproducible dataset of synthetic geometric primitive images (zero download)."""

    def __init__(
        self,
        num_samples: int = 256,
        image_size: int = 224,
        min_primitives: int = 15,
        max_primitives: int = 40,
        seed: int = 42,
        num_classes: int = 4,
        cache_in_memory: bool = True,
    ) -> None:
        if num_samples < 1:
            raise ValueError("num_samples must be >= 1.")
        self.num_samples = int(num_samples)
        self.image_size = int(image_size)
        self.min_primitives = int(min_primitives)
        self.max_primitives = int(max_primitives)
        self.seed = int(seed)
        self.num_classes = max(2, int(num_classes))
        self.cache_in_memory = bool(cache_in_memory)
        self._cache: List[Optional[Tuple[torch.Tensor, int]]] = [None] * self.num_samples

    def __len__(self) -> int:
        return self.num_samples

    def _build_item(self, idx: int) -> Tuple[torch.Tensor, int]:
        rng = np.random.default_rng(self.seed * 100_003 + idx)
        label = int(idx % self.num_classes)
        palette_id = label % len(_PALETTES)
        pil_img = generate_synthetic_image(
            image_size=self.image_size,
            min_primitives=self.min_primitives,
            max_primitives=self.max_primitives,
            rng=rng,
            palette_id=palette_id,
        )
        tensor = pil_to_normalized_tensor(pil_img, image_size=self.image_size)
        return tensor, label

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(idx)
        if self.cache_in_memory and self._cache[idx] is not None:
            return self._cache[idx]  # type: ignore[return-value]
        item = self._build_item(idx)
        if self.cache_in_memory:
            self._cache[idx] = item
        return item


class ImageFolderDataset(Dataset):
    """Load RGB images from a flat directory or class-per-subdirectory folder."""

    def __init__(
        self,
        root: Union[str, Path],
        image_size: int = 224,
        max_images: Optional[int] = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {self.root}")
        self.image_size = int(image_size)

        paths = sorted(
            p
            for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_images is not None:
            paths = paths[: int(max_images)]
        if not paths:
            raise ValueError(f"No supported RGB image files found in: {self.root}")

        self.paths: List[Path] = paths
        subdirs = sorted({p.parent.relative_to(self.root).parts[0] for p in paths if p.parent != self.root})
        if len(subdirs) >= 2:
            self.class_to_idx = {name: i for i, name in enumerate(subdirs)}
            self.labels = [
                self.class_to_idx[p.parent.relative_to(self.root).parts[0]]
                if p.parent != self.root
                else 0
                for p in paths
            ]
        else:
            self.class_to_idx = {"default": 0}
            self.labels = [0] * len(paths)

    @property
    def num_classes(self) -> int:
        return max(2, len(self.class_to_idx))

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            tensor = pil_to_normalized_tensor(img, image_size=self.image_size)
        return tensor, self.labels[idx]
