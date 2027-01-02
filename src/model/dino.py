"""DINOv2 feature extraction (REPA alignment + copy check) and Laplacian sharpness metrics."""
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from src.config import latent_hw, patch_grid


def laplacian_variance(img: Image.Image | np.ndarray) -> float:
    """Discrete 3x3 variance of Laplacian on grayscale [0, 255] image (no OpenCV required)."""
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            else:
                arr = arr[..., 0] * 0.299 + arr[..., 1] * 0.587 + arr[..., 2] * 0.114
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return 0.0
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    return float(np.var(lap))


class TinyDINOv2:
    """Deterministic CPU surrogate returning patch tokens matching DiT grid and pooled copy vectors."""

    def __init__(self, c: dict, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        lh, lw = latent_hw(c["model"])
        p = c["model"]["patch"]
        self.grid_h = patch_grid(lh, p)
        self.grid_w = patch_grid(lw, p)
        self.grid = self.grid_h  # backwards-compatible alias for square configs (gh == gw)
        self.dim = int(c.get("dino", {}).get("dim", 32))

    def to_device(self, device: torch.device) -> None:
        self.device = device

    def to_cpu(self) -> None:
        self.device = torch.device("cpu")

    @torch.inference_mode()
    def extract(self, images: list[Image.Image] | Tensor) -> tuple[Tensor, Tensor]:
        if isinstance(images, Tensor):
            if images.size(0) == 0:
                return (
                    torch.empty((0, self.grid_h * self.grid_w, self.dim), dtype=torch.float32),
                    torch.empty((0, self.dim), dtype=torch.float32),
                )
            if images.ndim == 4 and images.shape[-1] == 3 and images.shape[1] != 3:
                x = images.permute(0, 3, 1, 2).contiguous().float()
            else:
                x = images.float()
            if images.dtype == torch.uint8 or x.max() > 1.5:
                x = x / 255.0
            x = x.clamp(0.0, 1.0)
        else:
            if not images:
                return (
                    torch.empty((0, self.grid_h * self.grid_w, self.dim), dtype=torch.float32),
                    torch.empty((0, self.dim), dtype=torch.float32),
                )
            x = torch.stack([
                torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32)).permute(2, 0, 1) / 255.0
                for im in images
            ]).clamp(0.0, 1.0)
        pooled_grid = F.adaptive_avg_pool2d(x, (self.grid_h, self.grid_w))  # [B, 3, GH, GW]
        flat = pooled_grid.flatten(2).transpose(1, 2)  # [B, GH*GW, 3]
        # Repeat/truncate deterministically into dim without random weights so copy-check is exact.
        reps = (self.dim + 2) // 3
        patches = flat.repeat(1, 1, reps)[..., : self.dim].contiguous()
        pooled = F.normalize(patches.mean(dim=1), dim=-1, eps=1e-6)
        return patches.cpu().contiguous(), pooled.cpu().contiguous()


class RealDINOv2:
    """facebook/dinov2-base wrapper yielding 16x16 patch tokens at 224 px and normalized CLS embeddings."""

    def __init__(self, c: dict, device: torch.device):
        from transformers import AutoImageProcessor, AutoModel
        cfg = c.get("dino", {})
        name = cfg.get("model", "facebook/dinov2-base")
        revision = cfg.get("revision")
        self.device = device
        self.image_size = int(cfg.get("image_size", 224))
        lh, lw = latent_hw(c["model"])
        p = c["model"]["patch"]
        self.target_grid_h = patch_grid(lh, p)
        self.target_grid_w = patch_grid(lw, p)
        self.target_grid = self.target_grid_h  # backwards-compatible for square configs (gh == gw)
        self.processor = AutoImageProcessor.from_pretrained(name, revision=revision)
        self.net = AutoModel.from_pretrained(name, revision=revision, use_safetensors=True).eval().requires_grad_(False).to(device)
        self._norm_cache: dict[str, tuple[Tensor, Tensor]] = {}

    def to_device(self, device: torch.device) -> None:
        self.device = device
        self.net.to(device)

    def to_cpu(self) -> None:
        self.net.cpu()
        self.device = torch.device("cpu")

    @torch.inference_mode()
    def extract(self, images: list[Image.Image] | Tensor) -> tuple[Tensor, Tensor]:
        if isinstance(images, Tensor):
            if images.size(0) == 0:
                dim = int(getattr(self.net.config, "hidden_size", 768))
                return (
                    torch.empty((0, self.target_grid_h * self.target_grid_w, dim), dtype=torch.float32),
                    torch.empty((0, dim), dtype=torch.float32),
                )
            # Keep tensor preprocessing on-device (no float->uint8->numpy->PIL round-trip).
            if images.ndim == 4 and images.shape[-1] == 3 and images.shape[1] != 3:
                x = images.permute(0, 3, 1, 2).contiguous()
            else:
                x = images
            x = x.to(self.device, dtype=torch.float32, non_blocking=True)
            if images.dtype == torch.uint8 or (x.numel() > 0 and x.max() > 1.5):
                x = x / 255.0
            x = x.clamp(0.0, 1.0)
            if x.shape[-2] != self.image_size or x.shape[-1] != self.image_size:
                x = F.interpolate(
                    x, size=(self.image_size, self.image_size),
                    mode="bicubic", align_corners=False, antialias=True,
                ).clamp(0.0, 1.0)
            dev_key = str(self.device)
            cached_norm = self._norm_cache.get(dev_key)
            if cached_norm is None:
                mean_vals = getattr(self.processor, "image_mean", (0.485, 0.456, 0.406))
                std_vals = getattr(self.processor, "image_std", (0.229, 0.224, 0.225))
                mean = torch.tensor(mean_vals, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
                std = torch.tensor(std_vals, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
                cached_norm = (mean, std)
                self._norm_cache[dev_key] = cached_norm
            mean, std = cached_norm
            inputs = {"pixel_values": (x - mean) / std}
        else:
            if not images:
                dim = int(getattr(self.net.config, "hidden_size", 768))
                return (
                    torch.empty((0, self.target_grid_h * self.target_grid_w, dim), dtype=torch.float32),
                    torch.empty((0, dim), dtype=torch.float32),
                )
            pil = [im.convert("RGB") for im in images]
            inputs = self.processor(
                images=pil,
                size={"height": self.image_size, "width": self.image_size},
                do_center_crop=False,
                return_tensors="pt",
            ).to(self.device)
        with torch.autocast("cuda", enabled=(self.device.type == "cuda"), dtype=torch.float16):
            out = self.net(**inputs).last_hidden_state
        cls = F.normalize(out[:, 0].float(), dim=-1, eps=1e-6).cpu()
        registers = int(getattr(self.net.config, "num_register_tokens", 0) or 0)
        patches = out[:, 1 + registers:].float()
        want_tokens = self.target_grid_h * self.target_grid_w
        side = int(round(patches.shape[1] ** 0.5))
        is_square_src = side * side == patches.shape[1]
        if patches.shape[1] != want_tokens or (self.target_grid_h != self.target_grid_w and is_square_src):
            if not is_square_src:
                raise ValueError("DINO patch tokens do not form a square spatial grid")
            grid = patches.transpose(1, 2).reshape(patches.shape[0], patches.shape[2], side, side)
            grid = F.interpolate(grid, size=(self.target_grid_h, self.target_grid_w), mode="bilinear", align_corners=False)
            patches = grid.flatten(2).transpose(1, 2)
        return patches.cpu().contiguous(), cls.contiguous()
