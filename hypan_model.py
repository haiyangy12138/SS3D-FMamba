import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from Mamba3D import Mamba


class CreateSpectral(nn.Module):
    def __init__(self, dim, spe_se_ratio=2):
        super().__init__()
        self.dim = dim
        self.spe_se_ratio = spe_se_ratio
        self.out_dim = self.dim
        self.hidden_dim = int(self.dim * self.spe_se_ratio)
        self.pooling = nn.AdaptiveAvgPool2d((1, 1))
        self.attention = nn.Sequential(
            nn.Conv3d(self.dim, self.hidden_dim, (3, 1, 1), (1, 1, 1), (1, 0, 0)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(self.hidden_dim, self.out_dim, (3, 1, 1), (1, 1, 1), (1, 0, 0)),
        )

    def forward(self, x):
        b, c, l, h, w = x.shape
        x = x.reshape(b, c * l, h, w)
        x = self.pooling(x)
        x = x.reshape(b, c, l, 1, 1)
        x = self.attention(x)
        return x


class CreateSpatial(nn.Module):
    def __init__(self, input_dim, dim, spa_se_ratio=2):
        super().__init__()
        self.dim = dim
        self.input_dim = input_dim
        self.spa_se_ratio = spa_se_ratio
        self.out_dim = self.dim
        self.hidden_dim = int(self.dim * self.spa_se_ratio)
        self.attention = nn.Sequential(
            nn.Conv2d(self.input_dim, self.hidden_dim, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(self.hidden_dim, self.out_dim, 3, 1, 1),
        )

    def forward(self, x):
        x = self.attention(x)
        return x.unsqueeze(2)


class ThreeDMambaBlock(nn.Module):
    def __init__(
        self, spe_channel, spa_channel, H, W, C, spe_se_ratio=0.5, spa_se_ratio=0.5, scan_curve="h8"
    ):
        super().__init__()
        self.spa_channel = spa_channel
        self.spe_channel = spe_channel
        self.spe_se_ratio = spe_se_ratio
        self.spa_se_ratio = spa_se_ratio
        self.norm = nn.LayerNorm(self.spe_channel)
        self.norm1 = nn.LayerNorm(self.spe_channel)
        self.block = Mamba(
            self.spe_channel,
            expand=1,
            d_state=8,
            bimamba_type="v10",
            input_h=H,
            input_w=W,
            input_c=C,
            strict_v10_restore=True,
            v10_scan_curve=scan_curve,
        )
        self.spectral = CreateSpectral(self.spe_channel, self.spe_se_ratio)
        self.spatial = CreateSpatial(self.spa_channel, self.spe_channel, self.spa_se_ratio)
        self.H = H
        self.W = W
        self.C = C

    def forward(self, input_1, input_2):
        ms = input_1
        spectral = self.spectral(input_1)
        spatial = self.spatial(input_2)
        input = torch.mul(spatial, spectral)
        skip = ms
        input = rearrange(input, "b l c h w -> b (c h w) l", c=self.C, h=self.H, w=self.W)
        input = self.norm(input)
        ms = rearrange(ms, "b l c h w -> b (c h w) l", c=self.C, h=self.H, w=self.W)
        ms = self.norm1(ms)
        output = self.block(ms, extra_emb=input)
        out = rearrange(output, "b (c h w) l -> b l c h w", c=self.C, h=self.H, w=self.W)
        return out + skip


class SingleMambaBlock(nn.Module):
    def __init__(self, dim, H, W):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.H = H
        self.W = W
        self.block = Mamba(dim, expand=1, d_state=8, bimamba_type="v6", input_h=H, input_w=W)

    def forward(self, input):
        input = rearrange(input, "b c h w -> b (h w) c", h=self.H, w=self.W)
        skip = input
        input = self.norm(input)
        output = self.block(input)
        return rearrange(output + skip, "b (h w) c -> b c h w", h=self.H, w=self.W)


class mambaResBlock(nn.Module):
    def __init__(self, dim, H, W):
        super().__init__()
        self.conv1 = SingleMambaBlock(dim, H, W)
        self.conv2 = SingleMambaBlock(dim, H, W)
        self.relu = nn.ReLU()

    def forward(self, x):
        rs1 = self.relu(self.conv1(x))
        rs1 = self.conv2(rs1)
        rs = torch.add(x, rs1)
        return rs


class SpeAttention(nn.Module):
    def __init__(self, channels=48):
        super().__init__()
        self.pooling = nn.AdaptiveMaxPool2d((1, 1))
        self.block = nn.Sequential(
            nn.Linear(1, channels),
            nn.LayerNorm(channels),
            Mamba(channels, expand=1, d_state=8, bimamba_type="v2"),
            nn.Linear(channels, 1),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, input):
        input = self.pooling(input)
        output = self.block(input.squeeze(-1)).unsqueeze(-1)
        return self.sigmoid(output)


class ConvNet3D(nn.Module):
    def __init__(
        self,
        spe_channel=None,
        spa_channel=24,
        spectral_dim=102,
        spatial_dim=1,
        layer_num=4,
        scale=4,
        spe_se_ratio=1,
        spa_se_ratio=1,
        H=64,
        W=64,
        C=None,
        scan_curve="h8",
    ):
        super().__init__()
        if scan_curve not in ("h8",):
            raise ValueError(f"Unknown hyperspectral scan {scan_curve!r}")
        self.scan_curve = scan_curve
        if C is not None and C != spectral_dim:
            raise ValueError(f"Scan depth {C} must match the input band count {spectral_dim}")
        if spe_channel is None:
            spe_channel = 32
        self.spe_channel = spe_channel
        self.spa_channel = spa_channel
        self.spectral_dim = self.C = spectral_dim
        self.spatial_dim = spatial_dim
        self.layer_num = layer_num
        self.scale = scale
        self.H, self.W = (H, W)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        spatial_inputs = spatial_dim + spectral_dim
        self.raise_spa_dim = nn.Sequential(
            nn.Conv2d(spatial_inputs, spa_channel, 3, 1, 1), self.relu
        )
        self.raise_spe_dim = nn.Sequential(nn.Conv3d(1, spe_channel, 3, 1, 1), self.relu)
        self.restore_dim = nn.Conv3d(spe_channel, 1, 3, 1, 1)
        self.spectral_attention = SpeAttention(spectral_dim)
        self.spectral_layers = nn.ModuleList()
        self.spatial_layers = nn.ModuleList()
        for _ in range(layer_num):
            self.spatial_layers.append(mambaResBlock(spa_channel, H, W))
            self.spectral_layers.append(
                ThreeDMambaBlock(
                    spe_channel,
                    spa_channel,
                    H,
                    W,
                    spectral_dim,
                    spe_se_ratio,
                    spa_se_ratio,
                    scan_curve,
                )
            )

    def forward(self, x, y):
        skip = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        if skip.shape[1:] != (self.C, self.H, self.W) or y.shape[1:] != (
            self.spatial_dim,
            self.H,
            self.W,
        ):
            raise ValueError(f"Expected {self.C} HS bands and a {self.H}x{self.W} PAN tile")
        inputs = [skip, y]
        spatial = self.raise_spa_dim(torch.cat(inputs, dim=1))
        volume = self.raise_spe_dim(skip.unsqueeze(1))
        for spe_layer, spa_layer in zip(self.spectral_layers, self.spatial_layers):
            spatial = spa_layer(spatial)
            volume = spe_layer(volume, spatial)
        detail = self.restore_dim(volume).squeeze(1)
        return self.spectral_attention(skip) * detail + skip
