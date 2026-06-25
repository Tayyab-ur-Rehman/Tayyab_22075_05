import math

import torch
import torch.nn as nn


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / max(half_dim - 1, 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None].float() * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        if self.dim % 2 == 1:
            embeddings = torch.cat(
                [embeddings, torch.zeros_like(embeddings[:, :1])], dim=-1
            )
        return embeddings


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.time_layer = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(),
        )

    def forward(self, x, t):
        x = self.block1(x)
        time_embedding = self.time_layer(t)[:, :, None, None]
        x = x + time_embedding
        x = self.block2(x)
        return x


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels, time_dim)

    def forward(self, x, t):
        x = self.pool(x)
        x = self.conv(x, t)
        return x


class Up(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, time_dim):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, in_channels // 2, kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_channels // 2 + skip_channels, out_channels, time_dim)

    def forward(self, x, skip_x, t):
        x = self.up(x)
        if x.shape[-2:] != skip_x.shape[-2:]:
            x = torch.nn.functional.interpolate(
                x, size=skip_x.shape[-2:], mode="bilinear", align_corners=False
            )
        x = torch.cat([skip_x, x], dim=1)
        x = self.conv(x, t)
        return x


class UNetDenoiser(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, time_dim=256, base_channels=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.inc = DoubleConv(in_channels, base_channels, time_dim)
        self.down1 = Down(base_channels, base_channels * 2, time_dim)
        self.down2 = Down(base_channels * 2, base_channels * 4, time_dim)
        self.down3 = Down(base_channels * 4, base_channels * 8, time_dim)
        self.bot1 = DoubleConv(base_channels * 8, base_channels * 8, time_dim)
        self.up1 = Up(base_channels * 8, base_channels * 4, base_channels * 4, time_dim)
        self.up2 = Up(base_channels * 4, base_channels * 2, base_channels * 2, time_dim)
        self.up3 = Up(base_channels * 2, base_channels, base_channels, time_dim)
        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x, t):
        t = self.time_mlp(t)
        x1 = self.inc(x, t)
        x2 = self.down1(x1, t)
        x3 = self.down2(x2, t)
        x4 = self.down3(x3, t)
        x4 = self.bot1(x4, t)
        x = self.up1(x4, x3, t)
        x = self.up2(x, x2, t)
        x = self.up3(x, x1, t)
        return self.outc(x)
