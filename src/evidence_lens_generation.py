"""Inference for the Evidence Lens DCGAN and class-conditioned DDPM notebooks."""

from collections.abc import Callable
import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .checkpoint_utils import validate_checkpoint_file
from .dcgan import DCGANGenerator

def timestep_embedding(timesteps, dim):

    half_dim = dim // 2

    emb_scale = math.log(10000) / (half_dim - 1)

    emb = torch.exp(
        torch.arange(
            half_dim,
            device=timesteps.device
        ) * -emb_scale
    )

    emb = timesteps.float()[:, None] * emb[None, :]

    return torch.cat([
        torch.sin(emb),
        torch.cos(emb)
    ], dim=1)

class ResBlock(nn.Module):

    def __init__(self, in_channels, out_channels, emb_dim):

        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            3,
            padding=1
        )

        self.emb_proj = nn.Linear(
            emb_dim,
            out_channels
        )

        self.norm2 = nn.GroupNorm(
            8,
            out_channels
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            3,
            padding=1
        )

        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(
                in_channels,
                out_channels,
                1
            )
        )

    def forward(self, x, emb):

        h = F.silu(self.norm1(x))
        h = self.conv1(h)

        emb_out = self.emb_proj(F.silu(emb))

        h = h + emb_out[:, :, None, None]

        h = F.silu(self.norm2(h))
        h = self.conv2(h)

        return h + self.shortcut(x)

class ConditionalUNet(nn.Module):

    def __init__(self, image_channels=3, num_classes=2):

        super().__init__()

        emb_dim = 256

        self.time_mlp = nn.Sequential(
            nn.Linear(128, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )

        self.class_embedding = nn.Embedding(
            num_classes,
            emb_dim
        )

        self.input_conv = nn.Conv2d(
            image_channels, 64, 3, padding=1
        )

        # Encoder
        self.enc1 = ResBlock(64, 64, emb_dim)

        self.down1 = nn.Conv2d(
            64, 128, 4, stride=2, padding=1
        )

        self.enc2 = ResBlock(128, 128, emb_dim)

        self.down2 = nn.Conv2d(
            128, 256, 4, stride=2, padding=1
        )

        # Bottleneck
        self.mid = ResBlock(256, 256, emb_dim)

        # Decoder
        self.up1 = nn.Conv2d(
            256, 128, 3, padding=1
        )

        self.dec1 = ResBlock(256, 128, emb_dim)

        self.up2 = nn.Conv2d(
            128, 64, 3, padding=1
        )

        self.dec2 = ResBlock(128, 64, emb_dim)

        self.output_norm = nn.GroupNorm(8, 64)

        self.output_conv = nn.Conv2d(
            64, image_channels, 3, padding=1
        )

    def forward(self, x, timesteps, labels):

        t_emb = timestep_embedding(timesteps, 128)
        t_emb = self.time_mlp(t_emb)

        c_emb = self.class_embedding(labels)

        emb = t_emb + c_emb

        # Encoder
        x = self.input_conv(x)

        h1 = self.enc1(x, emb)

        h2 = self.enc2(
            self.down1(h1), emb
        )

        # Bottleneck
        x = self.down2(h2)

        x = self.mid(x, emb)

        # Decoder
        x = F.interpolate(
            x,
            size=h2.shape[-2:],
            mode="nearest"
        )

        x = self.up1(x)

        x = torch.cat([x, h2], dim=1)

        x = self.dec1(x, emb)

        x = F.interpolate(
            x,
            size=h1.shape[-2:],
            mode="nearest"
        )

        x = self.up2(x)

        x = torch.cat([x, h1], dim=1)

        x = self.dec2(x, emb)

        x = F.silu(self.output_norm(x))

        return self.output_conv(x)


def _to_image(sample: torch.Tensor) -> Image.Image:
    if not torch.isfinite(sample).all():
        raise RuntimeError("The model produced non-finite pixels.")
    pixels = ((sample.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())


class EvidenceLensGAN:
    def __init__(self, path: Path, device: torch.device) -> None:
        self.device = device
        weights = torch.load(
            validate_checkpoint_file(path, "Evidence Lens DCGAN"),
            map_location="cpu", weights_only=True,
        )
        # The notebook calls its generator stack "net"; the repository calls it "network".
        weights = {
            key.removeprefix("net.").removeprefix("network."): value
            for key, value in weights.items()
        }
        self.model = DCGANGenerator()
        self.model.network.load_state_dict(weights, strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def generate(self, seed: int) -> Image.Image:
        rng = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(1, 100, 1, 1, generator=rng, device=self.device)
        return _to_image(self.model(noise))


class EvidenceLensDDPM:
    def __init__(self, path: Path, device: torch.device) -> None:
        self.device = device
        checkpoint = torch.load(
            validate_checkpoint_file(path, "Evidence Lens DDPM"),
            map_location="cpu", weights_only=True,
        )
        config = checkpoint["config"]
        if config["image_size"] != 64 or config["timesteps"] != 1000:
            raise ValueError("Expected a 64×64 Evidence Lens checkpoint trained with 1,000 timesteps.")
        self.model = ConditionalUNet()
        self.model.load_state_dict(checkpoint["ema_state_dict"], strict=True)
        self.model.to(device).eval()
        self.epoch = int(checkpoint["epoch"])

        betas = torch.linspace(1e-4, 0.02, 1000, device=device)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(dim=0)
        previous = torch.cat([alpha_bars.new_ones(1), alpha_bars[:-1]])
        self.mean_scale = alphas.rsqrt()
        self.noise_scale = betas / (1 - alpha_bars).sqrt()
        self.posterior_std = (betas * (1 - previous) / (1 - alpha_bars)).sqrt()

    @torch.inference_mode()
    def generate(
        self, label: int, seed: int, progress: Callable[[float], None] | None = None,
    ) -> Image.Image:
        if label not in (0, 1):
            raise ValueError("Choose class 0 (Authentic) or 1 (Tampered).")
        rng = torch.Generator(device=self.device).manual_seed(seed)
        shape = (1, 3, 64, 64)
        x = torch.randn(shape, generator=rng, device=self.device)
        labels = torch.tensor([label], device=self.device)
        times = torch.arange(1000, device=self.device)
        for step, t in enumerate(range(999, -1, -1), start=1):
            predicted_noise = self.model(x, times[t:t + 1], labels)
            x = self.mean_scale[t] * (x - self.noise_scale[t] * predicted_noise)
            if t > 0:
                noise = torch.randn(shape, generator=rng, device=self.device)
                x = x + self.posterior_std[t] * noise
            if progress is not None and step % 25 == 0:
                progress(step / 1000)
        return _to_image(x)
